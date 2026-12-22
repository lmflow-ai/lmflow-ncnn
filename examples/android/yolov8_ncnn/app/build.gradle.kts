import java.io.File
import java.net.URI
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

fun verifySha256(file: File, expectedSha256: String) {
    if (expectedSha256.isBlank()) return
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buf = ByteArray(65536)
        while (true) {
            val n = input.read(buf)
            if (n <= 0) break
            digest.update(buf, 0, n)
        }
    }
    val actual = digest.digest().joinToString("") { "%02x".format(it) }
    check(actual.equals(expectedSha256, ignoreCase = true)) {
        "SHA-256 mismatch for ${file.name}: expected $expectedSha256, got $actual"
    }
}

fun downloadIfNeeded(url: String, dst: File, expectedSha256: String) {
    if (!dst.exists()) {
        dst.parentFile?.mkdirs()
        val tmp = File(dst.parentFile, "${dst.name}.part")
        logger.lifecycle("Downloading {} -> {}", url, dst.name)
        URI(url).toURL().openStream().use { input ->
            tmp.outputStream().use { output -> input.copyTo(output) }
        }
        verifySha256(tmp, expectedSha256)
        if (dst.exists()) dst.delete()
        check(tmp.renameTo(dst)) { "Failed to move ${tmp.absolutePath} to ${dst.absolutePath}" }
    } else {
        verifySha256(dst, expectedSha256)
    }
}

val lmflowSdkVersion: String = providers.gradleProperty("lmflowSdkVersion").orElse("0.7.0").get()
val lmflowSdkSha256: String = providers.gradleProperty("lmflowSdkSha256")
    .orElse("d8d4e40a19abb11af9d64b738d66a5a220568aeee0256a4fd43558e326bab340").get()
val externalLmflowSdkDir: String? =
    providers.gradleProperty("lmflowSdkDir").orNull
        ?: System.getenv("LMFLOW_SDK_DIR")?.takeIf { it.isNotBlank() }

val ncnnVersion: String = providers.gradleProperty("ncnnVersion").orElse("20261020").get()
val ncnnSha256: String = providers.gradleProperty("ncnnSha256")
    .orElse("6e0c5f9b397faf32b923de2ef6210af9bf375851869dceff06a8005331981086").get()
val externalNcnnSdkDir: String? =
    providers.gradleProperty("ncnnSdkDir").orNull
        ?: System.getenv("NCNN_SDK_DIR")?.takeIf { it.isNotBlank() }

val yoloCommitSha: String = providers.gradleProperty("yolov8CommitSha")
    .orElse("3faa3192acf40a71edb5820e9240bf45a17c9dfd").get()
val yoloParamSha256: String = providers.gradleProperty("yolov8ParamSha256")
    .orElse("bb2f26ccdb0981f4e8aed01b531079d3924b877e17ec1bfcfc45e9b7fb4f8d1a").get()
val yoloBinSha256: String = providers.gradleProperty("yolov8BinSha256")
    .orElse("c7c01d61a7b9b9fe5c5e5300dcc6413777de93083fe4765a2af190d94bc15dcf").get()
val externalYoloModelDir: String? =
    providers.gradleProperty("yolov8ModelDir").orNull
        ?: System.getenv("YOLOV8_MODEL_DIR")?.takeIf { it.isNotBlank() }

val lmflowNcnnSrcDir: File = file(
    providers.gradleProperty("lmflowNcnnSrcDir").orNull ?: "../../../../src",
).canonicalFile
val lmflowNdkVersion: String? = providers.gradleProperty("lmflowNdkVersion").orNull

val managedDepsDir = layout.projectDirectory.dir(".deps").asFile
val managedLmflowSdkDir = managedDepsDir.resolve("lmflow-v${lmflowSdkVersion}-android-arm64")
val managedNcnnSdkDir = managedDepsDir.resolve("ncnn-${ncnnVersion}-android-vulkan/arm64-v8a")
val managedModelDir = managedDepsDir.resolve("yolov8-assets")

val resolvedLmflowSdkDir = externalLmflowSdkDir?.let { file(it) } ?: managedLmflowSdkDir
val resolvedNcnnSdkDir = externalNcnnSdkDir?.let { file(it) } ?: managedNcnnSdkDir
val resolvedModelDir = externalYoloModelDir?.let { file(it) } ?: managedModelDir

val downloadLmflowSdk by tasks.registering {
    group = "lmflow"
    description = "Downloads and unpacks the prebuilt LMFlow android-arm64 native SDK."
    outputs.dir(resolvedLmflowSdkDir)
    onlyIf {
        if (externalLmflowSdkDir != null) {
            check(resolvedLmflowSdkDir.resolve("lib/cmake/lmflow/lmflowConfig.cmake").exists()) {
                "Configured lmflowSdkDir '$resolvedLmflowSdkDir' is missing lib/cmake/lmflow/lmflowConfig.cmake"
            }
            false
        } else {
            !managedLmflowSdkDir.resolve("lib/cmake/lmflow/lmflowConfig.cmake").exists()
        }
    }
    doLast {
        val archiveName = "lmflow-v${lmflowSdkVersion}-android-arm64.tar.gz"
        val archiveFile = managedDepsDir.resolve(archiveName)
        val url = "https://github.com/lmflow-ai/lmflow/releases/download/v${lmflowSdkVersion}/${archiveName}"
        downloadIfNeeded(url, archiveFile, lmflowSdkSha256)
        copy {
            from(tarTree(resources.gzip(archiveFile)))
            into(managedDepsDir)
        }
        check(managedLmflowSdkDir.resolve("lib/cmake/lmflow/lmflowConfig.cmake").exists()) {
            "Extracted LMFlow SDK at $managedLmflowSdkDir is missing lib/cmake/lmflow/lmflowConfig.cmake"
        }
    }
}

val downloadNcnnSdk by tasks.registering {
    group = "lmflow"
    description = "Downloads and unpacks the prebuilt Tencent NCNN android-vulkan SDK."
    outputs.dir(resolvedNcnnSdkDir)
    onlyIf {
        if (externalNcnnSdkDir != null) {
            check(resolvedNcnnSdkDir.resolve("lib/cmake/ncnn/ncnnConfig.cmake").exists()) {
                "Configured ncnnSdkDir '$resolvedNcnnSdkDir' is missing lib/cmake/ncnn/ncnnConfig.cmake"
            }
            false
        } else {
            !managedNcnnSdkDir.resolve("lib/cmake/ncnn/ncnnConfig.cmake").exists()
        }
    }
    doLast {
        val archiveName = "ncnn-${ncnnVersion}-android-vulkan.zip"
        val archiveFile = managedDepsDir.resolve(archiveName)
        val url = "https://github.com/Tencent/ncnn/releases/download/${ncnnVersion}/${archiveName}"
        downloadIfNeeded(url, archiveFile, ncnnSha256)
        copy {
            from(zipTree(archiveFile))
            into(managedDepsDir)
        }
        check(managedNcnnSdkDir.resolve("lib/cmake/ncnn/ncnnConfig.cmake").exists()) {
            "Extracted NCNN SDK at $managedNcnnSdkDir is missing lib/cmake/ncnn/ncnnConfig.cmake"
        }
    }
}

val downloadYoloV8Model by tasks.registering {
    group = "lmflow"
    description = "Downloads pinned YOLOv8n NCNN model assets (.param and .bin) with SHA-256 verification."
    outputs.dir(resolvedModelDir)
    onlyIf {
        if (externalYoloModelDir != null) {
            check(resolvedModelDir.resolve("yolov8n.ncnn.param").exists() &&
                resolvedModelDir.resolve("yolov8n.ncnn.bin").exists()) {
                "Configured yolov8ModelDir '$resolvedModelDir' must contain yolov8n.ncnn.param and yolov8n.ncnn.bin"
            }
            false
        } else {
            !(managedModelDir.resolve("yolov8n.ncnn.param").exists() &&
                managedModelDir.resolve("yolov8n.ncnn.bin").exists())
        }
    }
    doLast {
        val baseUrl = "https://raw.githubusercontent.com/nihui/ncnn-android-yolov8/${yoloCommitSha}/app/src/main/assets"
        downloadIfNeeded("$baseUrl/yolov8n.ncnn.param", managedModelDir.resolve("yolov8n.ncnn.param"), yoloParamSha256)
        downloadIfNeeded("$baseUrl/yolov8n.ncnn.bin", managedModelDir.resolve("yolov8n.ncnn.bin"), yoloBinSha256)
    }
}

android {
    namespace = "dev.lmflow.yolov8"
    compileSdk = 35
    if (!lmflowNdkVersion.isNullOrBlank()) {
        ndkVersion = lmflowNdkVersion
    }

    defaultConfig {
        applicationId = "dev.lmflow.yolov8"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.7.0"

        ndk {
            abiFilters += "arm64-v8a"
        }

        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DLMFLOW_ANDROID_SDK_DIR=${resolvedLmflowSdkDir.absolutePath}",
                    "-DNCNN_ANDROID_DIR=${resolvedNcnnSdkDir.absolutePath}",
                    "-DLMFLOW_NCNN_SRC_DIR=${lmflowNcnnSrcDir.absolutePath}",
                )
            }
        }
    }

    sourceSets {
        getByName("main") {
            assets.srcDir(resolvedModelDir)
        }
    }

    androidResources {
        noCompress += listOf("param", "bin")
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
}

tasks.matching {
    it.name.startsWith("configureCMake") || it.name.startsWith("buildCMake")
}.configureEach {
    dependsOn(downloadLmflowSdk, downloadNcnnSdk)
}

tasks.matching {
    it.name == "preBuild" || it.name.contains("Assets")
}.configureEach {
    dependsOn(downloadYoloV8Model)
}

dependencies {
    val cameraxVersion = "1.4.1"
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.7")
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")
}
