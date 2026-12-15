/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/custom_ops/op_update_cache.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/runtime/platform/runtime.h>

#include <gtest/gtest.h>

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using executorch::runtime::testing::TensorFactory;

class OpUpdateCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(OpUpdateCacheTest, WritesValueAtStartPos) {
  TensorFactory<ScalarType::Float> tf;
  Tensor value = tf.ones({1, 1, 2, 2});
  Tensor cache = tf.zeros({1, 3, 2, 2});
  Tensor out = tf.zeros({1});

  KernelRuntimeContext context{};
  torch::executor::native::update_cache_out(
      context, value, cache, /*start_pos=*/1, out);
  EXPECT_EQ(context.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(
      cache, tf.make({1, 3, 2, 2}, {0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0}));
}

TEST_F(OpUpdateCacheTest, NegativeStartPosDies) {
  TensorFactory<ScalarType::Float> tf;
  Tensor value = tf.ones({1, 1, 2, 2});
  Tensor cache = tf.zeros({1, 3, 2, 2});
  Tensor out = tf.zeros({1});

  KernelRuntimeContext context{};
  torch::executor::native::update_cache_out(
      context, value, cache, /*start_pos=*/-1, out);
  EXPECT_EQ(context.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(cache, tf.zeros({1, 3, 2, 2}));
}
