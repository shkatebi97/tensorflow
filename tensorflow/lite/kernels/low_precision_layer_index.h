/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_KERNELS_LOW_PRECISION_LAYER_INDEX_H_
#define TENSORFLOW_LITE_KERNELS_LOW_PRECISION_LAYER_INDEX_H_

#include <atomic>

namespace tflite {
namespace ops {
namespace builtin {

// Process-wide index shared by FullyConnected and Conv2D, so that
// LowPrecisionFC_Layers addresses both op types in one index space.
// (LowPrecision::FullyConnected::id is `static` in a FullPack header, i.e. one
// counter per .cc file.) The function-local static of an inline function is
// a single object across translation units.
inline long int NextLowPrecisionLayerId() {
  static std::atomic<long int> next_id{0};
  return next_id.fetch_add(1);
}

}  // namespace builtin
}  // namespace ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_LOW_PRECISION_LAYER_INDEX_H_
