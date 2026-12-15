/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/UnaryUfuncRealHBBF16ToFloatHBF16Test.h>

#include <gtest/gtest.h>

#include <cmath>

using executorch::aten::Tensor;
class OpExpOutTest
    : public torch::executor::testing::UnaryUfuncRealHBBF16ToFloatHBF16Test {
 protected:
  Tensor& op_out(const Tensor& self, Tensor& out) override {
    return torch::executor::aten::exp_outf(context_, self, out);
  }

  double op_reference(double x) const override {
    return std::exp(x);
  }

  torch::executor::testing::SupportedFeatures* get_supported_features()
      const override;
};

IMPLEMENT_UNARY_UFUNC_REALHB_TO_FLOATH_TEST(OpExpOutTest)

TEST_F(OpExpOutTest, MismatchedDimOrderDies) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle non-default dim order");
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Float>
      tf;

  Tensor in = tf.make({1, 2, 2, 2}, {0, 1, 2, 3, 4, 5, 6, 7});
  Tensor out = tf.full_channels_last({1, 2, 2, 2}, 0);

  ET_EXPECT_KERNEL_FAILURE(context_, op_out(in, out));
}
