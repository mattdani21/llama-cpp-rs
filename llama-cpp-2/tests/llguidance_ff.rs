#![cfg(feature = "llguidance")]

use std::sync::Arc;

use llama_cpp_2::llguidance_ff::{step_fast_forward, StepAction, StepError};
use llama_cpp_2::token::LlamaToken;
use llguidance::api::TopLevelGrammar;
use llguidance::earley::SlicedBiasComputer;
use llguidance::{Matcher, ParserFactory};
use toktrie::{
    ApproximateTokEnv, InferenceCapabilities, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv,
};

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

/// 256 single-byte tokens plus 0xFF-prefixed special tokens (final token is EOS).
fn canonical_byte_env() -> TokEnv {
    let mut words = (0u8..=255).map(|b| vec![b]).collect::<Vec<_>>();
    words.push(b"\xFF<|tool|>".to_vec());
    words.push(b"\xFF<|/tool|>".to_vec());
    words.push(b"\xFF<|user|>".to_vec());
    words.push(b"\xFF<|system|>".to_vec());
    words.push(b"\xFF<|assistant|>".to_vec());
    words.push(b"\xFF<|end|>".to_vec());
    let info = TokRxInfo::new(words.len() as u32, words.len() as u32 - 1);
    let env: TokEnv = Arc::new(CanonicalByteEnv {
        trie: TokTrie::from(&info, &words),
    });
    assert!(env.tokenize_is_canonical());
    env
}

/// 128 single-byte tokens plus one EOS token, used only for vocabulary-mismatch tests.
fn smaller_canonical_env() -> TokEnv {
    let mut words = (0u8..=127).map(|b| vec![b]).collect::<Vec<_>>();
    words.push(b"\xFF<|end|>".to_vec());
    let info = TokRxInfo::new(words.len() as u32, words.len() as u32 - 1);
    let env: TokEnv = Arc::new(CanonicalByteEnv {
        trie: TokTrie::from(&info, &words),
    });
    assert!(env.tokenize_is_canonical());
    env
}

fn build_ff_matcher(env: &TokEnv, lark: &str) -> Matcher {
    let caps = InferenceCapabilities {
        ff_tokens: true,
        ..Default::default()
    };
    let slices = SlicedBiasComputer::general_slices();
    let factory = ParserFactory::new(env, caps, &slices).expect("build parser factory");
    let grammar = TopLevelGrammar::from_lark(lark.to_string());
    let parser = factory.create_parser(grammar).expect("create parser");
    Matcher::new(Ok(parser))
}

fn bytes_to_tokens(bytes: &[u8]) -> Vec<LlamaToken> {
    bytes.iter().map(|&b| LlamaToken(i32::from(b))).collect()
}

fn mask_allows(packed_mask: &[u32], token_id: u32) -> bool {
    let idx = (token_id / 32) as usize;
    let bit = token_id % 32;
    packed_mask
        .get(idx)
        .is_some_and(|word| (word & (1u32 << bit)) != 0)
}

fn eos_token(env: &TokEnv) -> LlamaToken {
    LlamaToken(i32::try_from(env.tok_trie().eos_token()).expect("eos fits i32"))
}

// 1. Leading forced prefix drains without calling sample_fn.
#[test]
fn leading_forced_prefix_drains_without_sampling() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: "{\"k\":" /[0-9]/ "}""#);
    let eos = eos_token(&env);

    let action = step_fast_forward(
        &env,
        &mut matcher,
        32,
        16,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called when leading forced tokens exist"),
    )
    .expect("leading forced prefix should succeed");

    assert_eq!(
        action,
        StepAction::DecodeTokens {
            tokens: bytes_to_tokens(br#"{"k":"#),
            forced_count: 5,
        }
    );
    assert!(!matcher.is_stopped());
    assert!(!matcher.is_error());
}

// 2. Mid-generation sampled + trailing forced span, terminal stop, and idempotent stop.
#[test]
fn mid_generation_forced_span_and_terminal_stop_preserve_output() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: /[a-z]/ "\":\"" /[0-9]/ "}""#);
    let eos = eos_token(&env);

    let step1 = step_fast_forward(
        &env,
        &mut matcher,
        32,
        16,
        |t| t == eos,
        |packed_mask| {
            assert!(mask_allows(packed_mask, u32::from(b'x')));
            assert!(!mask_allows(packed_mask, u32::from(b'0')));
            Ok(LlamaToken(i32::from(b'x')))
        },
    )
    .expect("step 1 should decode sampled + trailing forced span");

    assert_eq!(
        step1,
        StepAction::DecodeTokens {
            tokens: bytes_to_tokens(br#"x":""#),
            forced_count: 3,
        }
    );

    let step2 = step_fast_forward(
        &env,
        &mut matcher,
        28,
        16,
        |t| t == eos,
        |packed_mask| {
            assert!(mask_allows(packed_mask, u32::from(b'7')));
            assert!(!mask_allows(packed_mask, u32::from(b'x')));
            Ok(LlamaToken(i32::from(b'7')))
        },
    )
    .expect("step 2 should preserve sampled + terminal forced token");

    assert_eq!(
        step2,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"7}"),
        }
    );
    assert!(matcher.is_stopped());
    assert!(!matcher.is_error());

    let step3 = step_fast_forward(
        &env,
        &mut matcher,
        26,
        16,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called on a stopped matcher"),
    )
    .expect("stopped matcher should stop idempotently");
    assert_eq!(
        step3,
        StepAction::Stop {
            trailing_tokens: Vec::new(),
        }
    );
}

// 3. Leading forced span clamps to max_remaining before n_ubatch validation and poisons matcher.
#[test]
fn leading_forced_span_clamps_before_batch_validation_and_discards_matcher() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: "abcdefgh" /[0-9]/"#);
    let eos = eos_token(&env);

    let action = step_fast_forward(
        &env,
        &mut matcher,
        3,
        4,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called during leading forced drain"),
    )
    .expect("clamp to max_remaining must occur before n_ubatch validation");

    assert_eq!(
        action,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"abc"),
        }
    );
    assert!(matcher.is_error());

    let err = step_fast_forward(
        &env,
        &mut matcher,
        10,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'0'))),
    )
    .expect_err("reusing matcher after truncated leading drain must fail closed");
    assert!(matches!(err, StepError::Matcher(_)));
}

// 4. Trailing forced span clamps to max_remaining before n_ubatch validation and poisons matcher.
#[test]
fn trailing_forced_span_clamps_before_batch_validation_and_discards_matcher() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: /[a-z]/ "abcdefgh" /[0-9]/"#);
    let eos = eos_token(&env);

    let action = step_fast_forward(
        &env,
        &mut matcher,
        3,
        4,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'q'))),
    )
    .expect("trailing forced span must clamp before n_ubatch validation");

    assert_eq!(
        action,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"qab"),
        }
    );
    assert!(matcher.is_error());

    let err = step_fast_forward(
        &env,
        &mut matcher,
        10,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'0'))),
    )
    .expect_err("reusing matcher after truncated trailing drain must fail closed");
    assert!(matches!(err, StepError::Matcher(_)));
}

// 5. Exact-budget forced span larger than n_ubatch stops without MicroBatchOverflow.
#[test]
fn exact_budget_forced_span_larger_than_n_ubatch_stops_without_overflow() {
    let env = canonical_byte_env();
    let eos = eos_token(&env);

    // Leading: exact 8 forced tokens with max_remaining = 8 and n_ubatch = 4.
    let mut leading = build_ff_matcher(&env, r#"start: "abcdefgh" /[0-9]/"#);
    let action1 = step_fast_forward(
        &env,
        &mut leading,
        8,
        4,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called for leading forced span"),
    )
    .expect("exact-budget leading forced span should stop without overflow");
    assert_eq!(
        action1,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"abcdefgh"),
        }
    );
    // Grammar has not accepted, so the exhausted-budget stop must poison the matcher.
    assert!(leading.is_error());
    let reuse_leading = step_fast_forward(
        &env,
        &mut leading,
        8,
        8,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'0'))),
    )
    .expect_err("reusing matcher after exact-budget non-stopped stop must fail closed");
    assert!(matches!(reuse_leading, StepError::Matcher(_)));

    // Trailing: 1 sampled + 6 forced = 7 tokens with max_remaining = 7 and n_ubatch = 4.
    let mut trailing = build_ff_matcher(&env, r#"start: /[a-z]/ "abcdef" /[0-9]/"#);
    let action2 = step_fast_forward(
        &env,
        &mut trailing,
        7,
        4,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'm'))),
    )
    .expect("exact-budget trailing forced span should stop without overflow");
    assert_eq!(
        action2,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"mabcdef"),
        }
    );
    // Grammar has not accepted, so the exhausted-budget stop must poison the matcher.
    assert!(trailing.is_error());
    let reuse_trailing = step_fast_forward(
        &env,
        &mut trailing,
        8,
        8,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'0'))),
    )
    .expect_err("reusing matcher after exact-budget non-stopped stop must fail closed");
    assert!(matches!(reuse_trailing, StepError::Matcher(_)));
}

// 6. Zero budget stops immediately without calling sample_fn or poisoning matcher.
#[test]
fn zero_budget_stops_immediately() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: "abc" /[0-9]/"#);
    let eos = eos_token(&env);

    let action = step_fast_forward(
        &env,
        &mut matcher,
        0,
        16,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called with zero budget"),
    )
    .expect("zero budget should stop cleanly");

    assert_eq!(
        action,
        StepAction::Stop {
            trailing_tokens: Vec::new(),
        }
    );
    assert!(!matcher.is_error());
}

// 7. n_ubatch == 0 fails closed with InvalidMicroBatchSize and poisons matcher.
#[test]
fn n_ubatch_zero_fails_closed_and_discards_matcher() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: /[0-9]/"#);
    let eos = eos_token(&env);

    let err = step_fast_forward(
        &env,
        &mut matcher,
        8,
        0,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called when n_ubatch == 0"),
    )
    .expect_err("n_ubatch == 0 must error");

    assert!(matches!(&err, StepError::InvalidMicroBatchSize));
    assert_eq!(
        err.to_string(),
        "invalid micro-batch size: n_ubatch must be > 0"
    );
    assert!(matcher.is_error());
}

// 8. Leading forced span overflow errors, never chunks, and poisons matcher.
#[test]
fn n_ubatch_overflow_leading_errors_never_chunks_and_discards_matcher() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: "abcdefgh" /[0-9]/"#);
    let eos = eos_token(&env);

    let err = step_fast_forward(
        &env,
        &mut matcher,
        32,
        4,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called during leading overflow"),
    )
    .expect_err("leading span > n_ubatch must fail closed");

    assert!(matches!(
        &err,
        StepError::MicroBatchOverflow {
            required: 8,
            n_ubatch: 4,
        }
    ));
    assert_eq!(
        err.to_string(),
        "fast-forward decode span of 8 tokens exceeds n_ubatch (4); failing closed without chunking"
    );
    assert!(matcher.is_error());

    let reuse = step_fast_forward(
        &env,
        &mut matcher,
        32,
        32,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'0'))),
    )
    .expect_err("matcher must remain unusable after overflow error");
    assert!(matches!(reuse, StepError::Matcher(_)));
}

// 9. Trailing forced span overflow errors, never chunks, and poisons matcher.
#[test]
fn n_ubatch_overflow_trailing_errors_never_chunks_and_discards_matcher() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: /[a-z]/ "abcdef" /[0-9]/"#);
    let eos = eos_token(&env);

    let err = step_fast_forward(
        &env,
        &mut matcher,
        32,
        4,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'z'))),
    )
    .expect_err("sampled + trailing forced span > n_ubatch must fail closed");

    assert!(matches!(
        &err,
        StepError::MicroBatchOverflow {
            required: 7,
            n_ubatch: 4,
        }
    ));
    assert_eq!(
        err.to_string(),
        "fast-forward decode span of 7 tokens exceeds n_ubatch (4); failing closed without chunking"
    );
    assert!(matcher.is_error());

    let reuse = step_fast_forward(
        &env,
        &mut matcher,
        32,
        32,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'0'))),
    )
    .expect_err("matcher must remain unusable after trailing overflow error");
    assert!(matches!(reuse, StepError::Matcher(_)));
}

// 10. Invalid sampled tokens and callback errors fail closed and poison matcher.
#[test]
fn invalid_sampled_tokens_and_callback_errors_fail_closed_and_discard_matcher() {
    let env = canonical_byte_env();
    let eos = eos_token(&env);

    let mut m1 = build_ff_matcher(&env, r#"start: /[0-9]+/"#);
    let err = step_fast_forward(
        &env,
        &mut m1,
        8,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'a'))),
    )
    .expect_err("disallowed token must error");
    assert!(matches!(
        &err,
        StepError::DisallowedToken(t) if t.0 == i32::from(b'a')
    ));
    assert_eq!(
        err.to_string(),
        format!(
            "sampled token {} is not allowed by the grammar mask",
            i32::from(b'a')
        )
    );
    assert!(m1.is_error());

    let mut m2 = build_ff_matcher(&env, r#"start: /[0-9]+/"#);
    let err = step_fast_forward(
        &env,
        &mut m2,
        8,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(-1)),
    )
    .expect_err("negative token id must error");
    assert!(matches!(&err, StepError::DisallowedToken(t) if t.0 == -1));
    assert!(m2.is_error());

    let mut m3 = build_ff_matcher(&env, r#"start: /[0-9]+/"#);
    let err = step_fast_forward(
        &env,
        &mut m3,
        8,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(999_999)),
    )
    .expect_err("out-of-vocab token id must error");
    assert!(matches!(&err, StepError::DisallowedToken(t) if t.0 == 999_999));
    assert!(m3.is_error());

    let mut m4 = build_ff_matcher(&env, r#"start: /[0-9]+/"#);
    let err = step_fast_forward(
        &env,
        &mut m4,
        8,
        16,
        |t| t == eos,
        |_mask| Err(StepError::Sampling("nan logits".to_string())),
    )
    .expect_err("callback error must propagate");
    assert!(matches!(&err, StepError::Sampling(msg) if msg == "nan logits"));
    assert_eq!(err.to_string(), "sampling callback error: nan logits");
    assert!(m4.is_error());
}

// 11. Sampled registered EOG stops cleanly; custom non-EOS EOG stops and poisons matcher.
#[test]
fn eog_sampled_stops_without_emitting_eog() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: /[a-z]+/"#);
    let eos = eos_token(&env);

    let step1 = step_fast_forward(
        &env,
        &mut matcher,
        8,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'a'))),
    )
    .expect("first token should decode");
    assert_eq!(
        step1,
        StepAction::DecodeTokens {
            tokens: bytes_to_tokens(b"a"),
            forced_count: 0,
        }
    );

    let step2 = step_fast_forward(
        &env,
        &mut matcher,
        7,
        16,
        |t| t == eos,
        |packed_mask| {
            assert!(mask_allows(packed_mask, env.tok_trie().eos_token()));
            Ok(eos)
        },
    )
    .expect("sampling EOG should stop cleanly");
    assert_eq!(
        step2,
        StepAction::Stop {
            trailing_tokens: Vec::new(),
        }
    );
    assert!(matcher.is_stopped());
    assert!(!matcher.is_error());

    // Custom non-EOS stop token must not be emitted and must poison matcher.
    let mut custom = build_ff_matcher(&env, r#"start: /[a-z]+/"#);
    let custom_stop = LlamaToken(i32::from(b'z'));
    let action = step_fast_forward(
        &env,
        &mut custom,
        8,
        16,
        |t| t == custom_stop,
        |packed_mask| {
            assert!(mask_allows(packed_mask, u32::from(b'z')));
            Ok(custom_stop)
        },
    )
    .expect("custom non-EOS EOG should stop without emitting EOG");
    assert_eq!(
        action,
        StepAction::Stop {
            trailing_tokens: Vec::new(),
        }
    );
    assert!(custom.is_error());

    let reuse = step_fast_forward(
        &env,
        &mut custom,
        8,
        16,
        |t| t == custom_stop,
        |_mask| Ok(LlamaToken(i32::from(b'a'))),
    )
    .expect_err("reusing matcher after custom non-EOS EOG must fail closed");
    assert!(matches!(reuse, StepError::Matcher(_)));
}

// 12. EOG inside a forced span (leading and trailing) never emits EOG and poisons matcher.
#[test]
fn eog_inside_forced_span_never_emitted_and_preserves_prefix() {
    let env = canonical_byte_env();

    let mut leading = build_ff_matcher(&env, r#"start: "abc" /[0-9]/"#);
    let action1 = step_fast_forward(
        &env,
        &mut leading,
        16,
        16,
        |t| t == LlamaToken(i32::from(b'c')),
        |_mask| panic!("sample_fn must not be called during leading forced span"),
    )
    .expect("EOG inside leading forced span should stop without emitting EOG");
    assert_eq!(
        action1,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"ab"),
        }
    );
    assert!(leading.is_error());

    let mut trailing = build_ff_matcher(&env, r#"start: /[0-9]/ "abc" /[0-9]/"#);
    let action2 = step_fast_forward(
        &env,
        &mut trailing,
        16,
        16,
        |t| t == LlamaToken(i32::from(b'c')),
        |_mask| Ok(LlamaToken(i32::from(b'5'))),
    )
    .expect("EOG inside trailing forced span should stop without emitting EOG");
    assert_eq!(
        action2,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"5ab"),
        }
    );
    assert!(trailing.is_error());
}

// 13. Terminal sampled token and exact-budget single sampled token stop without extra decode.
#[test]
fn terminal_sampled_token_and_exact_budget_stop_without_extra_decode() {
    let env = canonical_byte_env();
    let eos = eos_token(&env);

    let mut m1 = build_ff_matcher(&env, r#"start: /[0-9]/"#);
    let action1 = step_fast_forward(
        &env,
        &mut m1,
        8,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'4'))),
    )
    .expect("terminal sampled token should stop and preserve output");
    assert_eq!(
        action1,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"4"),
        }
    );
    assert!(m1.is_stopped());
    assert!(!m1.is_error());

    let mut m2 = build_ff_matcher(&env, r#"start: /[a-z]+/"#);
    let action2 = step_fast_forward(
        &env,
        &mut m2,
        1,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'k'))),
    )
    .expect("exact budget should stop and preserve sampled token");
    assert_eq!(
        action2,
        StepAction::Stop {
            trailing_tokens: bytes_to_tokens(b"k"),
        }
    );
    // Budget exhausted while the grammar is not stopped: poison so reuse fails closed.
    assert!(m2.is_error());
    let reuse = step_fast_forward(
        &env,
        &mut m2,
        8,
        16,
        |t| t == eos,
        |_mask| Ok(LlamaToken(i32::from(b'k'))),
    )
    .expect_err("reusing matcher after exact-budget non-stopped stop must fail closed");
    assert!(matches!(reuse, StepError::Matcher(_)));
}

// 14. Non-canonical TokEnv rejected fail-closed and poisons matcher.
#[test]
fn non_canonical_tok_env_rejected_fail_closed() {
    let canonical = canonical_byte_env();
    let mut matcher = build_ff_matcher(&canonical, r#"start: /[0-9]/"#);
    let non_canonical: TokEnv = Arc::new(ApproximateTokEnv::new(canonical.tok_trie().clone()));
    let eos = eos_token(&canonical);

    assert!(!non_canonical.tokenize_is_canonical());
    let err = step_fast_forward(
        &non_canonical,
        &mut matcher,
        8,
        16,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called for non-canonical TokEnv"),
    )
    .expect_err("non-canonical TokEnv must be rejected");
    assert!(matches!(&err, StepError::NonCanonicalTokenizer));
    assert_eq!(
        err.to_string(),
        "fast-forward decoding requires a canonical TokEnv (tokenize_is_canonical() == true)"
    );
    assert!(matcher.is_error());
}

// 15. Vocabulary size mismatch between env and matcher.tok_env() rejected fail-closed.
#[test]
fn vocab_size_mismatch_between_env_and_matcher_rejected() {
    let env = canonical_byte_env();
    let mut matcher = build_ff_matcher(&env, r#"start: /[0-9]/"#);
    let eos = eos_token(&env);
    let other_env = smaller_canonical_env();

    let err = step_fast_forward(
        &other_env,
        &mut matcher,
        8,
        16,
        |t| t == eos,
        |_mask| panic!("sample_fn must not be called on vocab size mismatch"),
    )
    .expect_err("mismatched vocab sizes must fail closed");

    assert!(matches!(
        &err,
        StepError::VocabSizeMismatch {
            env_vocab_size,
            matcher_vocab_size,
        } if *env_vocab_size == other_env.tok_trie().vocab_size()
            && *matcher_vocab_size == env.tok_trie().vocab_size()
    ));
    assert_eq!(
        err.to_string(),
        format!(
            "TokEnv vocabulary size ({}) does not match matcher vocabulary size ({})",
            other_env.tok_trie().vocab_size(),
            env.tok_trie().vocab_size()
        )
    );
    assert!(matcher.is_error());
}

// 16. Public types expose the exact contract trait bounds.
#[test]
fn public_types_expose_contract_traits() {
    fn assert_step_action_traits<T: std::fmt::Debug + PartialEq + Eq>() {}
    fn assert_step_error_traits<T: std::fmt::Debug + std::fmt::Display + std::error::Error>() {}

    assert_step_action_traits::<StepAction>();
    assert_step_error_traits::<StepError>();
}
