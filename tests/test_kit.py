import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto

from deepgreen.kit_export import quantize
from deepgreen.kit_replay import interval, forecast_metrics, betas


class KitTest(unittest.TestCase):
    def test_e4m3fn_round_trip(self):
        x = np.random.default_rng(29).normal(size=(128,128)).astype("f")
        x[0] = 0
        graph = helper.make_graph([helper.make_node("Identity",["w"],["result"])],"probe",[],
            [helper.make_tensor_value_info("result",TensorProto.FLOAT,list(x.shape))],
            [numpy_helper.from_array(x,"w")])
        m = helper.make_model(graph,ir_version=9,opset_imports=[helper.make_opsetid("",19)])
        self.assertEqual(quantize(m),x.size)
        self.assertEqual(m.graph.initializer[0].data_type,TensorProto.FLOAT8E4M3FN)
        onnx.checker.check_model(m)
        out = ort.InferenceSession(m.SerializeToString(),providers=["CPUExecutionProvider"]).run(None,{})[0]
        np.testing.assert_array_equal(out[0],0)
        self.assertLess(np.sqrt(np.mean((out-x)**2)),.04)

    def test_units_matching_and_ranks(self):
        y = np.tile(np.arange(1.,13.)[:,None],(1,3))*.0001
        pred = y.copy()
        y[-1,:] = np.nan
        m = forecast_metrics(pred,y)
        self.assertEqual(m["n"],11)
        self.assertAlmostEqual(m["mae"],0)
        self.assertAlmostEqual(m["ic"],1)
        self.assertAlmostEqual(m["spread"],9)
        self.assertAlmostEqual(forecast_metrics(-pred,y)["ic"],-1)

    def test_beta_and_blocks(self):
        prices = np.exp(np.sin(np.arange(61))*.01)
        np.testing.assert_allclose(betas(np.stack([prices,prices**2]),prices),[1,2])
        np.testing.assert_allclose(interval(np.repeat(5.,20)),5.)

    def test_chart_rejects_ambiguous_inputs(self):
        from deepgreen.kit_overlay import match
        z = np.arange(8).reshape(2,2,2)
        static = np.arange(6).reshape(2,3)
        sigma = np.array([.2,.3])
        cache = dict(z=z[::-1].copy(),static_raw=static[::-1],sigma20=sigma[::-1])
        self.assertEqual(match(z,static,sigma,cache),[1,0])
        cache["z"][0] = z[0]
        with self.assertRaises(ValueError):
            match(z,static,sigma,cache)
