package org.example;

import org.neuralnetwork.*;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * Neural Network AI trained via Behavior Cloning.
 * 
 * Strategy: A simple rule-based AI plays, we record (state -> action) pairs.
 * Then we train the NN to predict those actions using cross-entropy loss.
 * This is supervised learning — stable, fast, no reward signal needed.
 */
public class NNAI {

    private static final String WEIGHTS_FILE = "nnai_weights.ser";
    private static final int TRAIN_EPOCHS = 30;
    private static final int BATCH_SIZE = 32;
    private static final double LEARNING_RATE = 0.01;
    private static final double MOMENTUM = 0.9;

    private final GamePanel gamePanel;

    // Neural network: 7 inputs -> 16 hidden (ReLU) -> 3 outputs (Softmax)
    DenseLayer dense1 = new DenseLayer(7, 16);
    ActivationReLU activation1 = new ActivationReLU();
    DenseLayer dense2 = new DenseLayer(16, 3);
    ActivationSoftmaxLossCategoricalCrossentropy lossActivation = new ActivationSoftmaxLossCategoricalCrossentropy();

    // SGD with momentum optimizer
    OptimizerSGDWithMomentum optimizer = new OptimizerSGDWithMomentum();
    {
        optimizer.learningRate = LEARNING_RATE;
        optimizer.momentum = MOMENTUM;
    }

    // Exploration: epsilon-greedy, decays over time
    private double epsilon = 0.1;
    private static final double EPSILON_DECAY = 0.9995;
    private static final double EPSILON_MIN = 0.01;

    // Training data buffer
    private double[][] stateBuffer = new double[5000][7];
    private int[] actionBuffer = new int[5000];
    private int bufferCount = 0;

    // Rule-based teacher AI
    private final RuleBasedAI teacher = new RuleBasedAI();

    // Count ticks for training
    private int tickCount = 0;
    private int trainInterval = 200; // Train every N ticks
    private int trainingPhase = 0; // 0 = collect, 1 = train, 2 = deploy

    public NNAI(GamePanel gamePanel) {
        this.gamePanel = gamePanel;
        
        // Delete old broken weights
        Path oldWeights = Path.of(WEIGHTS_FILE);
        if (Files.exists(oldWeights)) {
            try { Files.delete(oldWeights); } catch (IOException ignored) {}
            System.out.println("NNAI: Deleted old weights, starting fresh.");
        }
        
        loadWeights();
    }

    // ─── Weight Persistence ──────────────────────────────────────────

    public void saveWeights() {
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(WEIGHTS_FILE))) {
            oos.writeObject(dense1.weights);
            oos.writeObject(dense1.bias);
            oos.writeObject(dense2.weights);
            oos.writeObject(dense2.bias);
            System.out.println("NNAI: Weights saved after " + tickCount + " ticks.");
        } catch (IOException e) {
            System.err.println("Error saving weights: " + e.getMessage());
        }
    }

    @SuppressWarnings("unchecked")
    private void loadWeights() {
        File file = new File(WEIGHTS_FILE);
        if (!file.exists()) {
            System.out.println("NNAI: No saved weights — starting fresh.");
            return;
        }
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(file))) {
            dense1.weights = (double[][]) ois.readObject();
            dense1.bias = (double[][]) ois.readObject();
            dense2.weights = (double[][]) ois.readObject();
            dense2.bias = (double[][]) ois.readObject();
            System.out.println("NNAI: Loaded saved weights.");
        } catch (IOException | ClassNotFoundException e) {
            System.err.println("NNAI: Failed to load weights: " + e.getMessage());
        }
    }

    // ─── Game Loop ───────────────────────────────────────────────────

    public void tick(Ball ball, Player player) {
        tickCount++;

        // Compute input features
        double paddleCenter = player.y + GamePanel.PADDLE_HEIGHT / 2.0;
        double relativePos = (ball.y - paddleCenter) / (double) GamePanel.GAME_HEIGHT;

        double[] input = {
                ball.x / (double) GamePanel.GAME_WIDTH,
                ball.y / (double) GamePanel.GAME_HEIGHT,
                ball.vX / 10.0,
                ball.vY / 10.0,
                player.x / (double) GamePanel.GAME_WIDTH,
                player.y / (double) GamePanel.GAME_HEIGHT,
                relativePos
        };

        // ─── Collect data from teacher AI ────────────────────────────
        int teacherAction = teacher.getAction(ball, player);
        if (bufferCount < stateBuffer.length) {
            System.arraycopy(input, 0, stateBuffer[bufferCount], 0, 7);
            actionBuffer[bufferCount] = teacherAction;
            bufferCount++;
        }

        // ─── Collect enough data, then train ─────────────────────────
        if (tickCount % trainInterval == 0 && tickCount > trainInterval && bufferCount >= 200) {
            train();
            bufferCount = 0;
        }

        // ─── Forward pass through NN ─────────────────────────────────
        double[][] inputArr = new double[][]{input};
        dense1.forward(inputArr);
        activation1.forward(dense1.output);
        dense2.forward(activation1.output);
        double[][] probs = lossActivation.activationSoftmax.getNormValues(dense2.output);

        // Epsilon-greedy action selection
        int action;
        if (trainingPhase == 0 && Math.random() < epsilon) {
            action = (int) (Math.random() * 3);
        } else {
            action = argmax(probs[0]);
        }

        // Apply action to player 2 (AI)
        if (action == 0) {
            player.goUp();
            player.dontGoDown();
        } else if (action == 2) {
            player.goDown();
            player.dontGoUp();
        } else {
            player.dontGoUp();
            player.dontGoDown();
        }

        // Decay exploration
        epsilon = Math.max(EPSILON_MIN, epsilon * EPSILON_DECAY);
    }

    // ─── Behavior Cloning Training ──────────────────────────────────

    private void train() {
        int n = bufferCount;
        if (n < 50) return;

        System.out.println("NNAI: Training on " + n + " samples...");

        for (int epoch = 0; epoch < TRAIN_EPOCHS; epoch++) {
            // Shuffle data
            Integer[] indices = new Integer[n];
            for (int i = 0; i < n; i++) indices[i] = i;
            shuffle(indices);

            // Mini-batch SGD with gradient accumulation
            for (int batchStart = 0; batchStart < n; batchStart += BATCH_SIZE) {
                int batchEnd = Math.min(batchStart + BATCH_SIZE, n);
                int batchSize = batchEnd - batchStart;

                // Reset gradients before accumulating
                dense1.dWeights = null;
                dense1.dBiases = null;
                dense2.dWeights = null;
                dense2.dBiases = null;

                for (int b = batchStart; b < batchEnd; b++) {
                    int idx = indices[b];
                    
                    // Forward
                    double[][] inputArr = new double[][]{stateBuffer[idx]};
                    dense1.forward(inputArr);
                    activation1.forward(dense1.output);
                    dense2.forward(activation1.output);
                    lossActivation.activationSoftmax.forward(dense2.output);
                    lossActivation.output = lossActivation.activationSoftmax.output;

                    // Backward: softmax + cross-entropy gradient = output - target
                    double[][] delta = new double[1][3];
                    for (int j = 0; j < 3; j++) {
                        double target = (j == actionBuffer[idx]) ? 1.0 : 0.0;
                        delta[0][j] = (lossActivation.output[0][j] - target) / batchSize;
                    }
                    lossActivation.dInputs = delta;

                    // Backprop through layers (accumulates gradients)
                    dense2.backward(lossActivation.dInputs);
                    activation1.backward(dense2.dInputs);
                    dense1.backward(activation1.dInputs);
                }

                // Scale gradients by batch size (since we divided by batchSize in delta)
                // Actually we already divided, so no scaling needed
                
                // Apply optimizer
                optimizer.updateParamsWithMomentum(dense1);
                optimizer.updateParamsWithMomentum(dense2);

                // Reset gradients for next batch
                dense1.resetGradients();
                dense2.resetGradients();
            }

            if ((epoch + 1) % 10 == 0) {
                System.out.printf("NNAI: Epoch %d/%d done%n", epoch + 1, TRAIN_EPOCHS);
            }
        }

        System.out.println("NNAI: Training complete. Switching to deploy mode.");
        trainingPhase = 1;
        epsilon = 0.02;

        // Save after first training
        saveWeights();
    }

    private void shuffle(Integer[] arr) {
        Random r = new Random();
        for (int i = arr.length - 1; i > 0; i--) {
            int j = r.nextInt(i + 1);
            Integer tmp = arr[i];
            arr[i] = arr[j];
            arr[j] = tmp;
        }
    }

    private int argmax(double[] arr) {
        int best = 0;
        for (int i = 1; i < arr.length; i++) {
            if (arr[i] > arr[best]) best = i;
        }
        return best;
    }

    // ─── Rule-Based Teacher AI ──────────────────────────────────────

    private static class RuleBasedAI {
        int getAction(Ball ball, Player player) {
            double paddleCenter = player.y + GamePanel.PADDLE_HEIGHT / 2.0;
            double ballY = ball.y + GamePanel.BALL_SIZE / 2.0;

            // Only move when ball is heading toward AI
            if (ball.vX <= 0) {
                return 1; // Stay still when ball going away
            }

            // Predict where ball will be at paddle x position
            double timeToPaddle = (player.x - ball.x) / Math.max(0.1, Math.abs(ball.vX));
            double predictedY = ballY + ball.vY * timeToPaddle;

            // Handle bounces (reflect off top/bottom walls)
            double h = GamePanel.GAME_HEIGHT;
            while (predictedY < 0 || predictedY > h) {
                if (predictedY < 0) predictedY = -predictedY;
                if (predictedY > h) predictedY = 2 * h - predictedY;
            }

            double diff = predictedY - paddleCenter;
            if (diff < -8) return 0; // Move up
            if (diff > 8) return 2;  // Move down
            return 1; // Stay still
        }
    }
}
