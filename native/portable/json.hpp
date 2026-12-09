#pragma once
// Minimal strict JSON parser/serializer for the portable service's JSONL protocol.
// Only the shapes the service accepts are supported; anything malformed throws JsonError.
#include <cctype>
#include <cstdint>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct JsonError : std::runtime_error { using std::runtime_error::runtime_error; };

struct JsonValue {
 enum class Type { Null, Bool, Number, String, Array, Object };
 Type type = Type::Null;
 bool boolean = false;
 double number = 0;
 std::string str;
 std::vector<JsonValue> arr;
 std::map<std::string, JsonValue> obj;

 bool isObject() const { return type == Type::Object; }
 bool has(const std::string& key) const { return type == Type::Object && obj.count(key) > 0; }
 const JsonValue& at(const std::string& key) const {
  if (type != Type::Object || !obj.count(key)) throw JsonError("missing key: " + key);
  return obj.at(key);
 }
};

class JsonParser {
 const std::string& s_;
 size_t i_ = 0;
 void skipWs() { while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_; }
 char peek() { if (i_ >= s_.size()) throw JsonError("unexpected end"); return s_[i_]; }
 char get() { if (i_ >= s_.size()) throw JsonError("unexpected end"); return s_[i_++]; }
 void literal(const char* word) {
  for (const char* p = word; *p; ++p) if (get() != *p) throw JsonError("bad literal");
 }
 JsonValue parseString() {
  JsonValue v; v.type = JsonValue::Type::String;
  get(); // opening quote
  while (true) {
   char c = get();
   if (c == '"') break;
   if (c == '\\') {
    char e = get();
    switch (e) {
     case '"': v.str.push_back('"'); break;
     case '\\': v.str.push_back('\\'); break;
     case '/': v.str.push_back('/'); break;
     case 'b': v.str.push_back('\b'); break;
     case 'f': v.str.push_back('\f'); break;
     case 'n': v.str.push_back('\n'); break;
     case 'r': v.str.push_back('\r'); break;
     case 't': v.str.push_back('\t'); break;
     case 'u': {
      if (i_ + 4 > s_.size()) throw JsonError("bad unicode escape");
      unsigned code = 0;
      for (int k = 0; k < 4; ++k) {
       char h = get(); int d = std::isdigit((unsigned char)h) ? h - '0' : (std::tolower((unsigned char)h) - 'a' + 10);
       if (d < 0 || d > 15) throw JsonError("bad hex");
       code = code * 16 + unsigned(d);
      }
      if (code < 0x80) v.str.push_back(char(code));
      else if (code < 0x800) { v.str.push_back(char(0xC0 | (code >> 6))); v.str.push_back(char(0x80 | (code & 0x3F))); }
      else { v.str.push_back(char(0xE0 | (code >> 12))); v.str.push_back(char(0x80 | ((code >> 6) & 0x3F))); v.str.push_back(char(0x80 | (code & 0x3F))); }
      break;
     }
     default: throw JsonError("bad escape");
    }
   } else {
    if ((unsigned char)c < 0x20) throw JsonError("control character in string");
    v.str.push_back(c);
   }
  }
  return v;
 }
 JsonValue parseNumber() {
  size_t start = i_;
  if (peek() == '-') get();
  while (i_ < s_.size() && (std::isdigit((unsigned char)s_[i_]) || s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E' || s_[i_] == '+' || s_[i_] == '-')) ++i_;
  JsonValue v; v.type = JsonValue::Type::Number;
  try { v.number = std::stod(s_.substr(start, i_ - start)); } catch (...) { throw JsonError("bad number"); }
  return v;
 }
 JsonValue parseValue() {
  skipWs();
  char c = peek();
  if (c == '{') return parseObject();
  if (c == '[') return parseArray();
  if (c == '"') return parseString();
  if (c == 't') { literal("true"); JsonValue v; v.type = JsonValue::Type::Bool; v.boolean = true; return v; }
  if (c == 'f') { literal("false"); JsonValue v; v.type = JsonValue::Type::Bool; v.boolean = false; return v; }
  if (c == 'N' && s_.compare(i_, 3, "NaN") == 0) {
   i_ += 3; JsonValue v; v.type = JsonValue::Type::Number; v.number = std::nan(""); return v;
  }
  if (c == 'n') {
   // Accept the common NaN/Infinity scalar spellings as non-finite numbers so the
   // service's own finite-value validation (not the parser) decides the rejection.
   if (s_.compare(i_, 4, "null") == 0) { i_ += 4; return JsonValue{}; }
   if (s_.compare(i_, 3, "nan") == 0 || s_.compare(i_, 3, "NaN") == 0) { i_ += 3; JsonValue v; v.type = JsonValue::Type::Number; v.number = std::nan(""); return v; }
   throw JsonError("unexpected token");
  }
  if (c == 'I' && s_.compare(i_, 8, "Infinity") == 0) {
   i_ += 8; JsonValue v; v.type = JsonValue::Type::Number; v.number = std::numeric_limits<double>::infinity(); return v;
  }
  if (c == '-' && s_.compare(i_, 9, "-Infinity") == 0) {
   i_ += 9; JsonValue v; v.type = JsonValue::Type::Number; v.number = -std::numeric_limits<double>::infinity(); return v;
  }
  if (c == '-' || std::isdigit((unsigned char)c)) return parseNumber();
  throw JsonError("unexpected token");
 }
 JsonValue parseArray() {
  get(); JsonValue v; v.type = JsonValue::Type::Array;
  skipWs();
  if (peek() == ']') { get(); return v; }
  while (true) {
   v.arr.push_back(parseValue());
   skipWs();
   char c = get();
   if (c == ']') break;
   if (c != ',') throw JsonError("expected comma");
  }
  return v;
 }
 JsonValue parseObject() {
  get(); JsonValue v; v.type = JsonValue::Type::Object;
  skipWs();
  if (peek() == '}') { get(); return v; }
  while (true) {
   skipWs();
   if (peek() != '"') throw JsonError("expected string key");
   JsonValue key = parseString();
   skipWs();
   if (get() != ':') throw JsonError("expected colon");
   v.obj[key.str] = parseValue();
   skipWs();
   char c = get();
   if (c == '}') break;
   if (c != ',') throw JsonError("expected comma");
  }
  return v;
 }
public:
 explicit JsonParser(const std::string& line) : s_(line) {}
 JsonValue parse() { JsonValue v = parseValue(); skipWs(); if (i_ != s_.size()) throw JsonError("trailing data"); return v; }
};

inline JsonValue parseJson(const std::string& line) { return JsonParser(line).parse(); }

inline std::string jsonEscape(const std::string& s) {
 std::string out = "\"";
 for (char c : s) {
  switch (c) {
   case '"': out += "\\\""; break;
   case '\\': out += "\\\\"; break;
   case '\n': out += "\\n"; break;
   case '\r': out += "\\r"; break;
   case '\t': out += "\\t"; break;
   default:
    if ((unsigned char)c < 0x20) {
     char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char)c); out += buf;
    } else out += c;
  }
 }
 out.push_back('"');
 return out;
}

inline std::string jsonNumber(double v) {
 std::ostringstream out;
 out.precision(9);
 out << v;
 return out.str();
}
