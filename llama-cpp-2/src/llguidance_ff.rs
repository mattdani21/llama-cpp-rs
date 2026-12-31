//! Opt-in fast-forward constrained decoding adapter for `llguidance`.
//!
//! # Why this module exists
//!
//! Stock [`LlamaSampler::llguidance_tok_env`](crate::sampling::LlamaSampler::llguidance_tok_env)
//! builds a non-canonical [`toktrie::ApproximateTokEnv`] via `ApproximateTokEnv::new`
//! (`tokenize_is_canonical() == false`) directly from a GGUF vocabulary, and
//! [`LlamaSampler::from`](crate::sampling::LlamaSampler) samples one token per decode pass.
//!
//! An [`ApproximateTokEnv`](toktrie::ApproximateTokEnv) **cannot safely enable fast-forward
//! forcing** (`InferenceCapabilities { ff_tokens: true, .. }`): greedy trie tokenization does not
//! generally match a model's canonical BPE/Unigram merge rules, so forcing tokens through an
//! approximate tokenizer can inject out-of-distribution token splits or mismatched token IDs.
//! Accordingly, `llguidance` rejects `ff_tokens: true` on non-canonical environments, and
//! [`step_fast_forward`] additionally fails closed with [`StepError::NonCanonicalTokenizer`] if
//! given a non-canonical [`TokEnv`].
//!
//! When a caller supplies a **canonical** [`TokEnv`] aligned with the loaded GGUF vocabulary
//! (for example from a HuggingFace `tokenizer.json` verified against the model vocabulary at
//! startup), [`step_fast_forward`] drains deterministic forced spans
//! (`Matcher::compute_ff_tokens`) so the caller can feed `[sampled, ...forced]` into a single
//! [`LlamaBatch`](crate::llama_batch::LlamaBatch) micro-prefill with logits enabled only on the
//! final token.
//!
//! # Caller contract
//!
//! - **Caller ownership**: The caller supplies a canonical [`TokEnv`] aligned with the loaded
//!   GGUF vocabulary, owns the [`Matcher`] lifecycle, performs sampling, and drives KV decoding.
//! - **Prompt chunking (`last_batch_len`)**: When prefilling a prompt across one or more
//!   `ctx.decode` calls, track `last_batch_len` as the **actual length of the final submitted
//!   prompt chunk** (not necessarily `prompt_tokens.len()`). The logit row index for sampling is
//!   `last_batch_len - 1` relative to that final decoded batch.
//! - **Single micro-batch, final-token logits only**: On [`StepAction::DecodeTokens`], submit
//!   all returned `tokens` in a single [`LlamaBatch`](crate::llama_batch::LlamaBatch) with
//!   `logits = (i == tokens.len() - 1)`, then update `n_past += tokens.len()` and
//!   `last_batch_len = tokens.len()`.
//! - **Never chunk `n_ubatch` overflow**: [`step_fast_forward`] clamps emitted tokens to
//!   `max_remaining` **before** checking `n_ubatch`, and returns
//!   [`StepError::MicroBatchOverflow`] if a decode batch would exceed `n_ubatch` rather than
//!   silently chunking.
//! - **Discard `matcher` after errors, truncated/exhausted drains, or `Stop`**: After any
//!   `Err`, a budget-truncated or budget-exhausted drain, an EOG-cut forced span, or a
//!   non-stopping custom EOG token, [`step_fast_forward`] poisons the [`Matcher`] so
//!   accidental reuse fails closed. Callers must also stop using [`Matcher`] after
//!   [`StepAction::Stop`], since `trailing_tokens` are not decoded into the KV cache.
//! - **Packed mask layout**: The `sample_fn` callback receives `&[u32]` from
//!   [`toktrie::SimpleVob::as_slice`], where token ID `id` (`(id as usize) < vocab_size`) is
//!   allowed iff `(packed_mask[(id / 32) as usize] & (1u32 << (id % 32))) != 0`.
//!
//! # Example
//!
//! ```no_run
//! use llama_cpp_2::context::LlamaContext;
//! use llama_cpp_2::llama_batch::LlamaBatch;
//! use llama_cpp_2::llguidance_ff::{step_fast_forward, StepAction, StepError};
//! use llama_cpp_2::model::LlamaModel;
//! use llama_cpp_2::token::LlamaToken;
//! use llguidance::Matcher;
//! use toktrie::TokEnv;
//!
//! fn generate_fast_forward(
//!     model: &LlamaModel,
//!     ctx: &mut LlamaContext<'_>,
//!     tok_env: &TokEnv,
//!     mut matcher: Matcher,
//!     prompt_tokens: &[LlamaToken],
//!     max_tokens: usize,
//! ) -> Result<Vec<LlamaToken>, Box<dyn std::error::Error>> {
//!     if prompt_tokens.is_empty() {
//!         return Ok(Vec::new());
//!     }
//!     let n_vocab = usize::try_from(model.n_vocab())?;
//!     let n_ubatch = usize::try_from(ctx.n_ubatch())?;
//!     let mut batch = LlamaBatch::new(n_ubatch, 1);
//!
//!     // `last_batch_len` MUST be the length of the final submitted prompt chunk
//!     // (not necessarily `prompt_tokens.len()`), with logits read at `last_batch_len - 1`.
//!     let mut n_past: i32 = 0;
//!     let mut last_batch_len: usize = 0;
//!     let total_chunks = prompt_tokens.chunks(n_ubatch).len();
//!     for (chunk_idx, chunk) in prompt_tokens.chunks(n_ubatch).enumerate() {
//!         let is_final = chunk_idx + 1 == total_chunks;
//!         batch.clear();
//!         for (i, &tok) in chunk.iter().enumerate() {
//!             batch.add(tok, n_past + i32::try_from(i)?, &[0], is_final && i + 1 == chunk.len())?;
//!         }
//!         ctx.decode(&mut batch)?;
//!         n_past += i32::try_from(chunk.len())?;
//!         last_batch_len = chunk.len();
//!     }
//!
//!     let mut output_ids = Vec::with_capacity(max_tokens);
//!     while output_ids.len() < max_tokens {
//!         let last_logit_index = i32::try_from(last_batch_len - 1)?;
//!         let action = step_fast_forward(
//!             tok_env,
//!             &mut matcher,
//!             max_tokens - output_ids.len(),
//!             n_ubatch,
//!             |tok| model.vocab().is_eog(tok),
//!             |packed_mask| {
//!                 let logits = ctx.logits_ith(last_logit_index);
//!                 let mut best_id: Option<usize> = None;
//!                 let mut best_logit = f32::NEG_INFINITY;
//!                 for (id, &logit) in logits.iter().take(n_vocab).enumerate() {
//!                     let word = packed_mask.get(id / 32).copied().unwrap_or(0);
//!                     let allowed = (word & (1u32 << (id % 32))) != 0;
//!                     if allowed && !logit.is_nan() && (best_id.is_none() || logit > best_logit) {
//!                         best_id = Some(id);
//!                         best_logit = logit;
//!                     }
//!                 }
//!                 let id = best_id
//!                     .ok_or_else(|| StepError::Sampling("no finite allowed logit".into()))?;
//!                 let id_u32 = u32::try_from(id).map_err(|_| StepError::Sampling("id overflow".into()))?;
//!                 Ok(LlamaToken(i32::try_from(id_u32).map_err(|_| StepError::InvalidTokenId(id_u32))?))
//!             },
//!         )?;
//!         match action {
//!             StepAction::Stop { trailing_tokens } => {
//!                 output_ids.extend(trailing_tokens);
//!                 break;
//!             }
//!             StepAction::DecodeTokens { tokens, .. } => {
//!                 output_ids.extend_from_slice(&tokens);
//!                 batch.clear();
//!                 let last = tokens.len() - 1;
//!                 for (i, &tok) in tokens.iter().enumerate() {
//!                     batch.add(tok, n_past + i32::try_from(i)?, &[0], i == last)?;
//!                 }
//!                 ctx.decode(&mut batch)?;
//!                 n_past += i32::try_from(tokens.len())?;
//!                 last_batch_len = tokens.len();
//!             }
//!         }
//!     }
//!     Ok(output_ids)
//! }
//! # let _ = generate_fast_forward;
//! ```

use llguidance::Matcher;
use toktrie::{TokEnv, INVALID_TOKEN};

use crate::token::LlamaToken;

/// Action returned by [`step_fast_forward`] describing how the caller should advance decoding.
#[derive(Debug, PartialEq, Eq)]
pub enum StepAction {
    /// Emit all `tokens` and submit them in a single [`LlamaBatch`](crate::llama_batch::LlamaBatch)
    /// to [`LlamaContext::decode`](crate::context::LlamaContext::decode), requesting logits only
    /// on the final token (`tokens.len() - 1`).
    DecodeTokens {
        /// Non-empty token span to emit and decode (`1 <= tokens.len() <= n_ubatch`,
        /// `tokens.len() <= max_remaining`, guaranteed to contain no EOG tokens).
        tokens: Vec<LlamaToken>,
        /// Number of tokens in `tokens` produced by `llguidance` fast-forward forcing
        /// (`tokens.len()` for a leading forced prefix, or `tokens.len() - 1` when preceded by
        /// one sampled token).
        forced_count: usize,
    },
    /// Emit `trailing_tokens` (if any) and stop generation.
    ///
    /// No further `LlamaContext::decode` call is required; callers should discard the `Matcher`.
    Stop {
        /// Terminal tokens produced before stopping (never contains an EOG token, and length is
        /// clamped to `max_remaining`).
        trailing_tokens: Vec<LlamaToken>,
    },
}

/// Errors returned by [`step_fast_forward`].
///
/// After receiving any `StepError`, callers must discard the `Matcher` (it is poisoned to fail
/// closed on accidental reuse).
#[derive(Debug, thiserror::Error)]
pub enum StepError {
    /// Fast-forward decoding requires a canonical [`TokEnv`] (`tokenize_is_canonical() == true`);
    /// approximate environments such as `LlamaSampler::llguidance_tok_env` are rejected.
    #[error("fast-forward decoding requires a canonical TokEnv (tokenize_is_canonical() == true)")]
    NonCanonicalTokenizer,

    /// The supplied `env` and `matcher`'s internal `TokEnv` disagree on vocabulary size.
    #[error(
        "TokEnv vocabulary size ({env_vocab_size}) does not match matcher vocabulary size ({matcher_vocab_size})"
    )]
    VocabSizeMismatch {
        /// Vocabulary size reported by the caller-supplied `env`.
        env_vocab_size: usize,
        /// Vocabulary size reported by `matcher.tok_env()`.
        matcher_vocab_size: usize,
    },

    /// `n_ubatch` must be strictly positive.
    #[error("invalid micro-batch size: n_ubatch must be > 0")]
    InvalidMicroBatchSize,

    /// The single-batch decode span exceeds `n_ubatch`; [`step_fast_forward`] never chunks.
    #[error(
        "fast-forward decode span of {required} tokens exceeds n_ubatch ({n_ubatch}); failing closed without chunking"
    )]
    MicroBatchOverflow {
        /// Number of tokens required for the single micro-batch decode.
        required: usize,
        /// Caller-supplied `n_ubatch` limit.
        n_ubatch: usize,
    },

    /// The grammar mask allowed zero tokens in a non-stopped state.
    #[error("grammar mask allowed no tokens")]
    EmptyMask,

    /// `sample_fn` returned a token that is out of bounds or disallowed by the grammar mask.
    #[error("sampled token {0} is not allowed by the grammar mask")]
    DisallowedToken(LlamaToken),

    /// `llguidance` produced a token ID outside the vocabulary or `i32` range.
    #[error("token id {0} is out of vocabulary or LlamaToken range")]
    InvalidTokenId(u32),

    /// Underlying `llguidance::Matcher` error or poisoned/cancelled matcher state.
    #[error("llguidance matcher error: {0}")]
    Matcher(String),

    /// Error returned by the caller's `sample_fn` callback.
    #[error("sampling callback error: {0}")]
    Sampling(String),
}

fn matcher_error(matcher: &Matcher) -> StepError {
    StepError::Matcher(
        matcher
            .get_error()
            .unwrap_or_else(|| "matcher entered an error state".to_string()),
    )
}

fn poison_matcher(matcher: &mut Matcher) {
    if !matcher.is_error() {
        let _ = matcher.consume_token(INVALID_TOKEN);
    }
}

fn token_id_to_llama(id: u32, vocab_size: usize) -> Result<LlamaToken, StepError> {
    if (id as usize) >= vocab_size {
        return Err(StepError::InvalidTokenId(id));
    }
    i32::try_from(id)
        .map(LlamaToken)
        .map_err(|_| StepError::InvalidTokenId(id))
}

fn drain_forced_span(
    matcher: &mut Matcher,
    mut tokens: Vec<LlamaToken>,
    ff: &[u32],
    vocab_size: usize,
    max_remaining: usize,
    n_ubatch: usize,
    is_eog: &impl Fn(LlamaToken) -> bool,
) -> Result<StepAction, StepError> {
    let mut stop_early = false;
    for &id in ff {
        let tok = token_id_to_llama(id, vocab_size).inspect_err(|_| poison_matcher(matcher))?;
        if is_eog(tok) || tokens.len() == max_remaining {
            stop_early = true;
            break;
        }
        tokens.push(tok);
    }
    if stop_early {
        poison_matcher(matcher);
        return Ok(StepAction::Stop {
            trailing_tokens: tokens,
        });
    }
    if !ff.is_empty() {
        matcher.consume_tokens(ff).map_err(|err| {
            poison_matcher(matcher);
            StepError::Matcher(err.to_string())
        })?;
        if matcher.is_error() {
            return Err(matcher_error(matcher));
        }
    }
    if matcher.is_stopped() || tokens.len() == max_remaining {
        // If the grammar has not accepted but the budget is exhausted, `trailing_tokens`
        // will not be decoded into the KV cache; poison the matcher so accidental reuse
        // fails closed instead of desynchronizing matcher state against the KV cache.
        if !matcher.is_stopped() {
            poison_matcher(matcher);
        }
        return Ok(StepAction::Stop {
            trailing_tokens: tokens,
        });
    }
    if tokens.len() > n_ubatch {
        poison_matcher(matcher);
        return Err(StepError::MicroBatchOverflow {
            required: tokens.len(),
            n_ubatch,
        });
    }
    Ok(StepAction::DecodeTokens {
        tokens,
        forced_count: ff.len(),
    })
}

/// Advance one constrained decoding turn with `llguidance` fast-forward micro-prefill.
///
/// # Semantics
///
/// 1. Validates that `env` and `matcher`'s tokenizer environment are canonical
///    (`tokenize_is_canonical() == true`), have matching vocabulary sizes, that `n_ubatch > 0`,
///    and that `matcher` is not already in an error/cancelled state.
/// 2. If `max_remaining == 0` or `matcher.is_stopped()`, returns
///    `Ok(StepAction::Stop { trailing_tokens: vec![] })` immediately without calling `sample_fn`.
/// 3. Drains any leading forced tokens (`matcher.compute_ff_tokens()`) before computing a mask,
///    clamping to `max_remaining` before `n_ubatch` validation and never emitting EOG.
/// 4. If no leading forced tokens are available, computes `matcher.compute_mask()`, invokes
///    `sample_fn(mask.as_slice())` with the packed `&[u32]` bitmask, and validates that the
///    sampled token is in bounds and allowed by the mask.
/// 5. If `is_eog(sampled)` is `true`, never emits it, consumes it if registered as a trie EOS
///    token, poisons `matcher` if it is not stopped afterward, and returns
///    `Ok(StepAction::Stop { trailing_tokens: vec![] })`.
/// 6. Consumes `sampled`; if stopped, returns `Ok(StepAction::Stop { trailing_tokens: vec![sampled] })`.
/// 7. Immediately drains any trailing forced span after `sampled` via the same rules.
///
/// # Errors
///
/// Returns [`StepError`] on non-canonical tokenizers, vocabulary mismatch, `n_ubatch == 0`,
/// `n_ubatch` overflow, empty mask, disallowed sampled token, sampler callback error, or
/// `llguidance` matcher failure. On any error, `matcher` is poisoned and must be discarded.
pub fn step_fast_forward<F>(
    env: &TokEnv,
    matcher: &mut Matcher,
    max_remaining: usize,
    n_ubatch: usize,
    is_eog: impl Fn(LlamaToken) -> bool,
    sample_fn: F,
) -> Result<StepAction, StepError>
where
    F: FnOnce(&[u32]) -> Result<LlamaToken, StepError>,
{
    if !env.tokenize_is_canonical() {
        poison_matcher(matcher);
        return Err(StepError::NonCanonicalTokenizer);
    }
    if n_ubatch == 0 {
        poison_matcher(matcher);
        return Err(StepError::InvalidMicroBatchSize);
    }
    if matcher.is_error() {
        return Err(matcher_error(matcher));
    }
    let matcher_env = matcher.tok_env().map_err(|err| {
        poison_matcher(matcher);
        StepError::Matcher(err.to_string())
    })?;
    if !matcher_env.tokenize_is_canonical() {
        poison_matcher(matcher);
        return Err(StepError::NonCanonicalTokenizer);
    }
    let (vocab_size, matcher_vocab_size) = (
        env.tok_trie().vocab_size(),
        matcher_env.tok_trie().vocab_size(),
    );
    if vocab_size != matcher_vocab_size {
        poison_matcher(matcher);
        return Err(StepError::VocabSizeMismatch {
            env_vocab_size: vocab_size,
            matcher_vocab_size,
        });
    }
    if max_remaining == 0 || matcher.is_stopped() {
        return Ok(StepAction::Stop {
            trailing_tokens: Vec::new(),
        });
    }

    let leading_ff = matcher.compute_ff_tokens();
    if matcher.is_error() {
        return Err(matcher_error(matcher));
    }
    if !leading_ff.is_empty() {
        let cap = leading_ff.len().min(max_remaining);
        return drain_forced_span(
            matcher,
            Vec::with_capacity(cap),
            &leading_ff,
            vocab_size,
            max_remaining,
            n_ubatch,
            &is_eog,
        );
    }

    let mask = matcher.compute_mask().map_err(|err| {
        poison_matcher(matcher);
        StepError::Matcher(err.to_string())
    })?;
    if mask.is_zero() {
        poison_matcher(matcher);
        return Err(StepError::EmptyMask);
    }
    let sampled = sample_fn(mask.as_slice()).inspect_err(|_| poison_matcher(matcher))?;
    let sampled_id = match u32::try_from(sampled.0) {
        Ok(id)
            if (id as usize) < vocab_size && (id as usize) < mask.len() && mask.is_allowed(id) =>
        {
            id
        }
        _ => {
            poison_matcher(matcher);
            return Err(StepError::DisallowedToken(sampled));
        }
    };

    if is_eog(sampled) {
        if matcher_env.tok_trie().eos_tokens().contains(&sampled_id) {
            matcher.consume_token(sampled_id).map_err(|err| {
                poison_matcher(matcher);
                StepError::Matcher(err.to_string())
            })?;
            if matcher.is_error() {
                return Err(matcher_error(matcher));
            }
        }
        if !matcher.is_stopped() {
            poison_matcher(matcher);
        }
        return Ok(StepAction::Stop {
            trailing_tokens: Vec::new(),
        });
    }

    matcher.consume_token(sampled_id).map_err(|err| {
        poison_matcher(matcher);
        StepError::Matcher(err.to_string())
    })?;
    if matcher.is_error() {
        return Err(matcher_error(matcher));
    }
    if matcher.is_stopped() {
        return Ok(StepAction::Stop {
            trailing_tokens: vec![sampled],
        });
    }

    let trailing_ff = matcher.compute_ff_tokens();
    if matcher.is_error() {
        return Err(matcher_error(matcher));
    }
    drain_forced_span(
        matcher,
        vec![sampled],
        &trailing_ff,
        vocab_size,
        max_remaining,
        n_ubatch,
        &is_eog,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use llguidance::api::TopLevelGrammar;
    use llguidance::earley::SlicedBiasComputer;
    use llguidance::ParserFactory;
    use toktrie::{InferenceCapabilities, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

    /// Explicit canonical byte tokenizer environment (`tokenize_is_canonical() == true`).
    struct CanonicalByteEnv {
        trie: TokTrie,
    }

    impl TokenizerEnv for CanonicalByteEnv {
        fn tok_trie(&self) -> &TokTrie {
            &self.trie
        }

        fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
            self.trie.greedy_tokenize(s)
        }

        fn tokenize_is_canonical(&self) -> bool {
            true
        }
    }

    fn canonical_byte_env() -> TokEnv {
        let mut words = (0u8..=255).map(|b| vec![b]).collect::<Vec<_>>();
        words.push(b"\xFF<|tool|>".to_vec());
        words.push(b"\xFF<|/tool|>".to_vec());
        words.push(b"\xFF<|user|>".to_vec());
        words.push(b"\xFF<|system|>".to_vec());
        words.push(b"\xFF<|assistant|>".to_vec());
        words.push(b"\xFF<|end|>".to_vec());
        let info = TokRxInfo::new(words.len() as u32, words.len() as u32 - 1);
        let env: TokEnv = std::sync::Arc::new(CanonicalByteEnv {
            trie: TokTrie::from(&info, &words),
        });
        assert!(env.tokenize_is_canonical());
        env
    }

    #[test]
    fn token_id_to_llama_validates_vocab_and_i32_bounds() {
        assert_eq!(token_id_to_llama(42, 128).unwrap(), LlamaToken(42));
        let err = token_id_to_llama(128, 128).unwrap_err();
        assert!(matches!(&err, StepError::InvalidTokenId(128)));
        assert_eq!(
            err.to_string(),
            "token id 128 is out of vocabulary or LlamaToken range"
        );
        let past_i32 = (i32::MAX as u32) + 1;
        assert!(matches!(
            token_id_to_llama(past_i32, usize::MAX),
            Err(StepError::InvalidTokenId(id)) if id == past_i32
        ));
        assert!(matches!(
            token_id_to_llama(u32::MAX, usize::MAX),
            Err(StepError::InvalidTokenId(u32::MAX))
        ));
    }

    #[test]
    fn poison_matcher_is_idempotent_and_matcher_error_formats() {
        let env = canonical_byte_env();
        let caps = InferenceCapabilities {
            ff_tokens: true,
            ..Default::default()
        };
        let slices = SlicedBiasComputer::general_slices();
        let factory = ParserFactory::new(&env, caps, &slices).expect("build parser factory");
        let parser = factory
            .create_parser(TopLevelGrammar::from_lark(r#"start: /[0-9]/"#.to_string()))
            .expect("create parser");
        let mut matcher = Matcher::new(Ok(parser));

        assert!(!matcher.is_error());
        poison_matcher(&mut matcher);
        assert!(matcher.is_error());
        let first_err = matcher_error(&matcher);
        assert!(matches!(&first_err, StepError::Matcher(_)));
        let first_msg = first_err.to_string();
        assert!(first_msg.starts_with("llguidance matcher error: "));

        poison_matcher(&mut matcher);
        assert!(matcher.is_error());
        let second_err = matcher_error(&matcher);
        assert!(matches!(&second_err, StepError::Matcher(_)));
        assert_eq!(second_err.to_string(), first_msg);
    }
}
