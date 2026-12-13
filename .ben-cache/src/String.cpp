#include "ben_common.hpp"

bool String__is_blank(const ben::String& self) {
  BEN_TRACE_FN("String__is_blank", "/home/ben/src/benos/benlang/stdlib/string.ben", 118);
  BEN_TRACE_LINE(119);
  return string__is_blank(self);
}

ben::Array<ben::String> String__split(const ben::String& self, const ben::String& sep) {
  BEN_TRACE_FN("String__split", "/home/ben/src/benos/benlang/stdlib/string.ben", 120);
  BEN_TRACE_LINE(121);
  return string__split(self, sep);
}

ben::String String__repeat(const ben::String& self, int64_t n) {
  BEN_TRACE_FN("String__repeat", "/home/ben/src/benos/benlang/stdlib/string.ben", 122);
  BEN_TRACE_LINE(123);
  return string__repeat(self, n);
}

bool String__has_prefix(const ben::String& self, const ben::String& pfx) {
  BEN_TRACE_FN("String__has_prefix", "/home/ben/src/benos/benlang/stdlib/string.ben", 124);
  BEN_TRACE_LINE(125);
  return string__has_prefix(self, pfx);
}

bool String__has_suffix(const ben::String& self, const ben::String& sfx) {
  BEN_TRACE_FN("String__has_suffix", "/home/ben/src/benos/benlang/stdlib/string.ben", 126);
  BEN_TRACE_LINE(127);
  return string__has_suffix(self, sfx);
}

bool String__contains(const ben::String& self, const ben::String& sub) {
  BEN_TRACE_FN("String__contains", "/home/ben/src/benos/benlang/stdlib/string.ben", 128);
  BEN_TRACE_LINE(129);
  return string__contains(self, sub);
}

int64_t String__index_of(const ben::String& self, const ben::String& needle) {
  BEN_TRACE_FN("String__index_of", "/home/ben/src/benos/benlang/stdlib/string.ben", 130);
  BEN_TRACE_LINE(131);
  return string__index_of(self, needle);
}

ben::String String__replace(const ben::String& self, const ben::Array<ben::String>& pairs) {
  BEN_TRACE_FN("String__replace", "/home/ben/src/benos/benlang/stdlib/string.ben", 132);
  BEN_TRACE_LINE(133);
  return string__replace_all(self, pairs);
}

ben::String String__substr(const ben::String& self, int64_t start, int64_t end_idx) {
  BEN_TRACE_FN("String__substr", "/home/ben/src/benos/benlang/stdlib/string.ben", 134);
  BEN_TRACE_LINE(135);
  return string__substr(self, start, end_idx);
}

ben::String String__strip_prefix(const ben::String& self, const ben::String& pfx) {
  BEN_TRACE_FN("String__strip_prefix", "/home/ben/src/benos/benlang/stdlib/string.ben", 136);
  BEN_TRACE_LINE(137);
  return string__strip_prefix(self, pfx);
}

ben::String String__pad_left(const ben::String& self, int64_t w) {
  BEN_TRACE_FN("String__pad_left", "/home/ben/src/benos/benlang/stdlib/string.ben", 138);
  BEN_TRACE_LINE(139);
  return string__pad_left(self, w);
}

ben::String String__pad_right(const ben::String& self, int64_t w) {
  BEN_TRACE_FN("String__pad_right", "/home/ben/src/benos/benlang/stdlib/string.ben", 140);
  BEN_TRACE_LINE(141);
  return string__pad_right(self, w);
}

ben::String String__to_ascii_lower(const ben::String& self) {
  BEN_TRACE_FN("String__to_ascii_lower", "/home/ben/src/benos/benlang/stdlib/string.ben", 142);
  BEN_TRACE_LINE(143);
  return string__to_ascii_lower(self);
}

ben::String String__escape_c(const ben::String& self) {
  BEN_TRACE_FN("String__escape_c", "/home/ben/src/benos/benlang/stdlib/string.ben", 144);
  BEN_TRACE_LINE(145);
  return string__escape_c(self);
}

int64_t String__parse_i64(const ben::String& self, int64_t fallback) {
  BEN_TRACE_FN("String__parse_i64", "/home/ben/src/benos/benlang/stdlib/string.ben", 146);
  BEN_TRACE_LINE(147);
  return string__parse_i64(self, fallback);
}

