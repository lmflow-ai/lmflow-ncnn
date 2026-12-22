#include <cstddef>
#include <cstdint>

// Prebuilt ncnn-20261020-android-vulkan was built against NDK r28+ (libc++ 19+),
// whose inline std::__ndk1::hash helpers reference std::__ndk1::__hash_memory.
// When linking with NDK r27 (libc++ 18), provide a deterministic 64-bit byte hash
// (FNV-1a + Murmur3 finalizer) with matching ABI symbol.
#if defined(__ANDROID__) && defined(_LIBCPP_VERSION) && (_LIBCPP_VERSION < 190000)
namespace std {
inline namespace __ndk1 {

__attribute__((visibility("default")))
size_t __hash_memory(const void* ptr, size_t size) noexcept {
  const auto* p = static_cast<const uint8_t*>(ptr);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < size; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return static_cast<size_t>(h);
}

}  // namespace __ndk1
}  // namespace std
#endif
