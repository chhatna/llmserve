#include <string>
#include <vector>

#include "llmserve/tokenizer.h"
#include "test_framework.h"

LLMSERVE_TEST(Tokenizer_BpeMergesAndRoundTrip) {
  llmserve::Tokenizer tok = llmserve::Tokenizer::BuildSyntheticForTesting(512);

  std::string text = "Once upon a time in the forest!\nLine 2:\t100%";
  std::vector<int> ids = tok.Encode(text, /*add_bos=*/true, /*add_eos=*/true);
  ASSERT_TRUE(ids.size() >= 3);
  ASSERT_EQ(ids.front(), tok.bos_id());
  ASSERT_EQ(ids.back(), tok.eos_id());

  // Merged token count should be strictly fewer than raw character count + 2.
  ASSERT_TRUE(ids.size() < text.size());

  std::string decoded = tok.Decode(ids);
  ASSERT_EQ(decoded, text);
}

LLMSERVE_TEST(Tokenizer_MultiByteUtf8ByteFallback) {
  llmserve::Tokenizer tok = llmserve::Tokenizer::BuildSyntheticForTesting(512);
  // Multi-byte UTF-8 characters (devanagari + math symbols) must round-trip via <0xXX> fallback.
  std::string utf8 = "C++20 \xE2\x86\x92 \xCE\xBB-calculus & \xF0\x9F\x9A\x80";
  std::vector<int> ids = tok.Encode(utf8, /*add_bos=*/false, /*add_eos=*/false);
  ASSERT_EQ(tok.Decode(ids), utf8);
}
