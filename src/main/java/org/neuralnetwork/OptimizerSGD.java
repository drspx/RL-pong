package org.neuralnetwork;

public class OptimizerSGD {

    public double learningRate = 0.1;


    public void updateParams(DenseLayer layer) {

        layer.weights = Matrix.applyFunction((d, w) -> w - learningRate * d, layer.dWeights, layer.weights);
        layer.bias = Matrix.applyFunction((d, b) -> b - learningRate * d, layer.dBiases, layer.bias);
    }
}
