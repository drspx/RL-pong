package org.neuralnetwork;

public class OptimizerSGDWithMomentum {

    public double learningRate = 1;
    public double currentLearningRate = learningRate;
    public double decay = 8e-8;
    public double iterations = 0;

    public double momentum = 0.9;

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

        // Weight momentum
        layer.weightMomentums = Matrix.addForEach(
                Matrix.scalar(momentum, layer.weightMomentums),
                Matrix.scalar(currentLearningRate, layer.dWeights));
        layer.weights = Matrix.applyFunction((m, w) -> w - m, layer.weightMomentums, layer.weights);

        // Bias momentum (fixed: was using plain SGD, now uses momentum)
        layer.biasMomentums = Matrix.addForEach(
                Matrix.scalar(momentum, layer.biasMomentums),
                Matrix.scalar(currentLearningRate, layer.dBiases));
        layer.bias = Matrix.applyFunction((m, b) -> b - m, layer.biasMomentums, layer.bias);
    }
}
