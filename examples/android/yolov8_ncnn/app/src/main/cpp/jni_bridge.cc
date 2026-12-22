#include <android/log.h>
#include <jni.h>
#include <pthread.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include <lmflow/flow.hpp>
#include <lmflow/flow_platform_log.hpp>

#include "yolo_engine.hpp"
#include "yolo_kernels.hpp"

namespace {

constexpr const char* kLogTag = "LMFlowYoloV8";

JavaVM* g_jvm = nullptr;
pthread_key_t g_detach_key;
bool g_detach_key_ready = false;
std::atomic<jmethodID> g_image_proxy_close_method{nullptr};

void DetachJvmOnThreadExit(void* marker) {
  if (marker != nullptr && g_jvm != nullptr) {
    g_jvm->DetachCurrentThread();
  }
}

JNIEnv* GetOrAttachJniEnv() {
  if (!g_jvm) return nullptr;
  JNIEnv* env = nullptr;
  const jint res = g_jvm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
  if (res == JNI_OK) return env;
  if (res == JNI_EDETACHED) {
    if (g_jvm->AttachCurrentThread(&env, nullptr) != JNI_OK) {
      __android_log_print(ANDROID_LOG_ERROR, kLogTag, "Failed to attach worker thread to JVM");
      return nullptr;
    }
    if (g_detach_key_ready) {
      pthread_setspecific(g_detach_key, reinterpret_cast<void*>(1));
    }
    return env;
  }
  return nullptr;
}

struct ImageProxyLease {
  jobject proxy_global_ref = nullptr;
  jmethodID close_method = nullptr;
  std::shared_ptr<std::atomic<int64_t>> active_leases;
};

extern "C" void ReleaseImageProxyLease(void* user_data) {
  std::unique_ptr<ImageProxyLease> lease(static_cast<ImageProxyLease*>(user_data));
  if (!lease) return;

  if (lease->active_leases) {
    lease->active_leases->fetch_sub(1, std::memory_order_acq_rel);
  }

  JNIEnv* env = GetOrAttachJniEnv();
  if (!env || !lease->proxy_global_ref) return;

  if (lease->close_method) {
    env->CallVoidMethod(lease->proxy_global_ref, lease->close_method);
    if (env->ExceptionCheck()) {
      env->ExceptionDescribe();
      env->ExceptionClear();
    }
  }
  env->DeleteGlobalRef(lease->proxy_global_ref);
}

bool ValidateRgbaBufferLayout(
    jlong capacity, jint pos, jint limit,
    jint width, jint height, jint row_stride, jint pixel_stride) {
  if (capacity <= 0 || pos < 0 || limit < pos || limit > capacity) return false;
  if (width <= 0 || height <= 0 || pixel_stride < 4) return false;
  if (row_stride < static_cast<int64_t>(width) * static_cast<int64_t>(pixel_stride)) {
    return false;
  }
  const int64_t available = static_cast<int64_t>(limit) - static_cast<int64_t>(pos);
  const int64_t last_row_offset =
      static_cast<int64_t>(height - 1) * static_cast<int64_t>(row_stride);
  const int64_t last_col_offset =
      static_cast<int64_t>(width - 1) * static_cast<int64_t>(pixel_stride);
  if (last_row_offset < 0 || last_col_offset < 0) return false;
  if (last_row_offset > available - 4) return false;
  if (last_col_offset > available - 4 - last_row_offset) return false;
  return true;
}

lmflow_yolov8::YoloEngine* FromHandle(jlong handle) {
  return reinterpret_cast<lmflow_yolov8::YoloEngine*>(handle);
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  g_jvm = vm;
  if (pthread_key_create(&g_detach_key, DetachJvmOnThreadExit) == 0) {
    g_detach_key_ready = true;
  }

  lmflow::InstallPlatformLogSink();
  lmflow_yolov8::RegisterYoloVisionKernels();

  __android_log_print(
      ANDROID_LOG_INFO, kLogTag,
      "Loaded LMFlow YOLOv8n NCNN JNI bridge (Core ABI v%u)",
      lmflow_kernel_abi_version());
  return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_lmflow_yolov8_LmFlowYoloEngine_nativeGpuName(JNIEnv* env, jobject) {
  const std::string gpu = lmflow_yolov8::GetVulkanDeviceSummary();
  return env->NewStringUTF(gpu.c_str());
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_lmflow_yolov8_LmFlowYoloEngine_nativeCreate(
    JNIEnv* env, jobject, jstring yaml_str, jclass image_proxy_class) {
  if (!yaml_str || !image_proxy_class) return 0;

  if (g_image_proxy_close_method.load(std::memory_order_acquire) == nullptr) {
    jmethodID close_mid = env->GetMethodID(image_proxy_class, "close", "()V");
    if (!close_mid) {
      if (env->ExceptionCheck()) env->ExceptionClear();
      __android_log_print(ANDROID_LOG_ERROR, kLogTag, "Unable to resolve ImageProxy.close()");
      return 0;
    }
    g_image_proxy_close_method.store(close_mid, std::memory_order_release);
  }

  const char* yaml_utf = env->GetStringUTFChars(yaml_str, nullptr);
  if (!yaml_utf) return 0;
  std::string yaml(yaml_utf);
  env->ReleaseStringUTFChars(yaml_str, yaml_utf);

  std::string error;
  auto engine = lmflow_yolov8::YoloEngine::Create(yaml, &error);
  if (!engine) {
    __android_log_print(
        ANDROID_LOG_ERROR, kLogTag, "YoloEngine::Create failed: %s", error.c_str());
    return 0;
  }
  return reinterpret_cast<jlong>(engine.release());
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_lmflow_yolov8_LmFlowYoloEngine_nativeSubmitFrame(
    JNIEnv* env, jobject, jlong handle,
    jobject image_proxy, jobject direct_buffer,
    jint buffer_pos, jint buffer_limit,
    jint width, jint height, jint row_stride, jint pixel_stride,
    jint rotation_deg, jboolean mirror_h, jlong timestamp_us) {
  auto* engine = FromHandle(handle);
  if (!engine || !image_proxy || !direct_buffer) {
    return static_cast<jint>(lmflow_yolov8::SubmitStatus::kNotAdopted);
  }
  if (!engine->IsRunning()) {
    return static_cast<jint>(lmflow_yolov8::SubmitStatus::kNotAdopted);
  }

  auto* base = static_cast<uint8_t*>(env->GetDirectBufferAddress(direct_buffer));
  const jlong capacity = env->GetDirectBufferCapacity(direct_buffer);
  if (!base || !ValidateRgbaBufferLayout(
                   capacity, buffer_pos, buffer_limit,
                   width, height, row_stride, pixel_stride)) {
    return static_cast<jint>(lmflow_yolov8::SubmitStatus::kNotAdopted);
  }

  jmethodID close_mid = g_image_proxy_close_method.load(std::memory_order_acquire);
  if (!close_mid) {
    return static_cast<jint>(lmflow_yolov8::SubmitStatus::kNotAdopted);
  }

  jobject global_proxy = env->NewGlobalRef(image_proxy);
  if (!global_proxy) {
    return static_cast<jint>(lmflow_yolov8::SubmitStatus::kNotAdopted);
  }

  auto lease = std::make_unique<ImageProxyLease>();
  lease->proxy_global_ref = global_proxy;
  lease->close_method = close_mid;
  lease->active_leases = engine->active_leases();
  lease->active_leases->fetch_add(1, std::memory_order_acq_rel);

  LMFlowBuffer buf{};
  buf.data = base + buffer_pos;
  buf.ndim = 3;
  buf.shape[0] = height;
  buf.shape[1] = width;
  buf.shape[2] = 4;
  buf.strides[0] = row_stride;
  buf.strides[1] = pixel_stride;
  buf.strides[2] = 1;
  buf.dtype = LMFLOW_DTYPE_U8;
  buf.flags = LMFLOW_BUF_FLAG_READONLY;
  buf.device = LMFLOW_DEVICE_CPU;
  buf.reserved[0] = 0;
  buf.reserved[1] = 0;

  ImageProxyLease* raw_lease = lease.release();
  const auto status = engine->SubmitZeroCopyFrame(
      buf, static_cast<int64_t>(timestamp_us),
      static_cast<int32_t>(rotation_deg), mirror_h == JNI_TRUE,
      ReleaseImageProxyLease, raw_lease);

  if (status == lmflow_yolov8::SubmitStatus::kNotAdopted) {
    raw_lease->active_leases->fetch_sub(1, std::memory_order_acq_rel);
    env->DeleteGlobalRef(raw_lease->proxy_global_ref);
    delete raw_lease;
  }
  return static_cast<jint>(status);
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_lmflow_yolov8_LmFlowYoloEngine_nativePoll(
    JNIEnv* env, jobject, jlong handle) {
  auto* engine = FromHandle(handle);
  if (!engine) return nullptr;
  const lmflow_yolov8::PolledResult res = engine->PollLatest();
  const std::string telemetry = lmflow_yolov8::YoloEngine::BuildTelemetryJson(res);
  return env->NewStringUTF(telemetry.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_lmflow_yolov8_LmFlowYoloEngine_nativePause(
    JNIEnv*, jobject, jlong handle) {
  auto* engine = FromHandle(handle);
  if (!engine) return JNI_FALSE;
  return engine->Pause(2000) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_lmflow_yolov8_LmFlowYoloEngine_nativeResume(
    JNIEnv*, jobject, jlong handle) {
  auto* engine = FromHandle(handle);
  if (!engine) return JNI_FALSE;
  std::string err;
  if (!engine->Resume(&err)) {
    __android_log_print(
        ANDROID_LOG_ERROR, kLogTag, "YoloEngine::Resume failed: %s", err.c_str());
    return JNI_FALSE;
  }
  return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_lmflow_yolov8_LmFlowYoloEngine_nativeDestroy(
    JNIEnv*, jobject, jlong handle) {
  delete FromHandle(handle);
}
