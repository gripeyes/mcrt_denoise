// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "OIDNDenoiserImpl.h"
#include <limits>

#include <scene_rdl2/common/rec_time/RecTime.h>
#include <scene_rdl2/render/logging/logging.h>

#include <iostream>
#include <string.h>

namespace moonray {
namespace denoiser {

OIDNDenoiserImpl::OIDNDenoiserImpl(OIDNDeviceType deviceType,
                                   int width,
                                   int height,
                                   bool useAlbedo,
                                   bool useNormals,
                                   std::string* errorMsg) :
    DenoiserImpl(width, height, useAlbedo, useNormals)
{
    mDeviceType = deviceType;

    switch (deviceType) {
    case OIDN_DEVICE_TYPE_DEFAULT:
        scene_rdl2::logging::Logger::info("Creating Open Image Denoise denoiser (default/best device)");
        break;
     case OIDN_DEVICE_TYPE_CPU:
        scene_rdl2::logging::Logger::info("Creating Open Image Denoise denoiser (CPU device)");
        break;
    case OIDN_DEVICE_TYPE_CUDA:
        scene_rdl2::logging::Logger::info("Creating Open Image Denoise denoiser (CUDA device)");
        break;
#ifdef PLATFORM_APPLE
    case OIDN_DEVICE_TYPE_METAL:
        scene_rdl2::logging::Logger::info("Creating Open Image Denoise denoiser (METAL device)");
        break;
#endif
    default:
        scene_rdl2::logging::Logger::info("Creating Open Image Denoise denoiser (unknown device)");
    }

    // Denoiser destroys this object on any initialization error. The destructor
    // owns every successfully acquired handle, including during partial setup.
    if (width <= 0 || height <= 0 || width > std::numeric_limits<int>::max() / 4 / height) {
        *errorMsg = "Invalid image size for Open Image Denoise";
        return;
    }
    const char* oidnErrorMessage = nullptr;
    mDevice = oidnNewDevice(deviceType);
    if (!mDevice) {
        oidnGetDeviceError(nullptr, &oidnErrorMessage);
        *errorMsg = oidnErrorMessage ? oidnErrorMessage : "Unable to create OIDN Device";
        return;
    }
    oidnCommitDevice(mDevice);
    if (oidnGetDeviceError(mDevice, &oidnErrorMessage) != OIDN_ERROR_NONE) {
        *errorMsg = oidnErrorMessage ? oidnErrorMessage : "Unable to commit OIDN Device";
        return;
    }
    mFilter = oidnNewFilter(mDevice, "RT");
    if (!mFilter) {
        *errorMsg = "Unable to create OIDN Filter";
        return;
    }
    oidnSetFilter1b(mFilter, "hdr", true);

    const size_t bufferSize = size_t(width) * height * 3 * sizeof(float);
    const auto bind = [&](const char* name, OIDNBuffer& buffer) {
        buffer = oidnNewBuffer(mDevice, bufferSize);
        if (!buffer) {
            *errorMsg = std::string("Unable to allocate OIDN buffer for ") + name;
            return false;
        }
        oidnSetFilterImage(mFilter, name, buffer, OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
        return true;
    };
    if (!bind("color", mInputBeauty3) || !bind("output", mOutput3) ||
        (mUseAlbedo && !bind("albedo", mInputAlbedo3)) ||
        (mUseNormals && !bind("normal", mInputNormals3))) {
        return;
    }

    oidnCommitFilter(mFilter);

    if (oidnGetDeviceError(mDevice, &oidnErrorMessage) != OIDN_ERROR_NONE) {
        *errorMsg = oidnErrorMessage ? oidnErrorMessage : "OIDN filter error";
        return;
    }
}

OIDNDenoiserImpl::~OIDNDenoiserImpl()
{
    switch (mDeviceType) {
    case OIDN_DEVICE_TYPE_DEFAULT:
        scene_rdl2::logging::Logger::info("Freeing Open Image Denoise denoiser (default/best device)");
        break;
     case OIDN_DEVICE_TYPE_CPU:
        scene_rdl2::logging::Logger::info("Freeing Open Image Denoise denoiser (CPU device)");
        break;
    case OIDN_DEVICE_TYPE_CUDA:
        scene_rdl2::logging::Logger::info("Freeing Open Image Denoise denoiser (CUDA device)");
        break;
#ifdef PLATFORM_APPLE
    case OIDN_DEVICE_TYPE_METAL:
        scene_rdl2::logging::Logger::info("Freeing Open Image Denoise denoiser (METAL device)");
        break;
#endif
    default:
        scene_rdl2::logging::Logger::info("Freeing Open Image Denoise denoiser (unknown device)");
    }

    if (mInputBeauty3) oidnReleaseBuffer(mInputBeauty3);
    if (mUseAlbedo && mInputAlbedo3) oidnReleaseBuffer(mInputAlbedo3);
    if (mUseNormals && mInputNormals3) oidnReleaseBuffer(mInputNormals3);
    if (mOutput3) oidnReleaseBuffer(mOutput3);

    if (mFilter) oidnReleaseFilter(mFilter);
    if (mDevice) oidnReleaseDevice(mDevice);
}

void 
OIDNDenoiserImpl::denoise(const float *inputBeauty,
                          const float *inputAlbedo,
                          const float *inputNormals,
                          float *output,
                          std::string* errorMsg)
{
    float* mInputBeauty3Ptr = (float*)oidnGetBufferData(mInputBeauty3);
    for (int i = 0; i < mWidth * mHeight; i++) {
        mInputBeauty3Ptr[i * 3] = inputBeauty[i * 4];
        mInputBeauty3Ptr[i * 3 + 1] = inputBeauty[i * 4 + 1];
        mInputBeauty3Ptr[i * 3 + 2] = inputBeauty[i * 4 + 2];
    }


    if (mUseAlbedo) {
        float* mInputAlbedo3Ptr = (float*)oidnGetBufferData(mInputAlbedo3);
        for (int i = 0; i < mWidth * mHeight; i++) {
            mInputAlbedo3Ptr[i * 3] = inputAlbedo[i * 4];
            mInputAlbedo3Ptr[i * 3 + 1] = inputAlbedo[i * 4 + 1];
            mInputAlbedo3Ptr[i * 3 + 2] = inputAlbedo[i * 4 + 2];
        }
    }

    if (mUseNormals) {
        float* mInputNormals3Ptr = (float*)oidnGetBufferData(mInputNormals3);
        for (int i = 0; i < mWidth * mHeight; i++) {
            mInputNormals3Ptr[i * 3] = inputNormals[i * 4];
            mInputNormals3Ptr[i * 3 + 1] = inputNormals[i * 4 + 1];
            mInputNormals3Ptr[i * 3 + 2] = inputNormals[i * 4 + 2];
        }
    }

    // scene_rdl2::rec_time::RecTime denoiseTimer;
    // denoiseTimer.start();

    oidnExecuteFilter(mFilter);

    const char* oidnErrorMessage;
    if (oidnGetDeviceError(mDevice, &oidnErrorMessage) != OIDN_ERROR_NONE) {
        *errorMsg = oidnErrorMessage ? oidnErrorMessage : "OIDN filter error";
        return;
    }

    // std::cerr << "OIDN denoise() elapsed time (s): " << denoiseTimer.end() << std::endl;

    float* mOutput3Ptr = (float*)oidnGetBufferData(mOutput3);
    for (int i = 0; i < mWidth * mHeight; i++) {
        output[i * 4] = mOutput3Ptr[i * 3];
        output[i * 4 + 1] = mOutput3Ptr[i * 3 + 1];
        output[i * 4 + 2] = mOutput3Ptr[i * 3 + 2];
        output[i * 4 + 3] = inputBeauty[i * 4 + 3];
    }
}

} // namespace denoiser
} // namespace moonray

