package org.neuralnetwork;

public class OptimizerSGDWithMomentum {

    public double learningRate = 1;
    public double currentLearningRate = learningRate;
    public double decay = 8e-8;
    public double iterations = 0;

    public double momentum = 0.9;
    private double[] weightMomentum;
    private double[][] biasMomentum;

    public void preUpdateParameters() {
        if (decay != 0) {
            currentLearningRate = learningRate * (1 / (1 + decay * iterations));
        }
    }

    public void postUpdateParameters() {
        ++iterations;
    }


    public void updateParamsWithMomentum(DenseLayer layer) {
        if (layer.weightMomentums == null) {
            layer.weightMomentums = Matrix.zeroesLike(layer.weights);
            layer.biasMomentums = Matrix.zeroesLike(layer.bias);
        }

        layer.weightMomentums = Matrix.addForEach(
                Matrix.scalar(momentum, layer.weightMomentums),
                Matrix.scalar(currentLearningRate, layer.dWeights));

        layer.weights = Matrix.applyFunction((d, w) -> w - d, layer.weightMomentums, layer.weights);
        layer.bias = Matrix.applyFunction((d, b) -> b - d, Matrix.scalar(currentLearningRate, layer.dBiases), layer.bias);
    }
}
