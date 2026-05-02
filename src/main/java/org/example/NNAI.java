package org.example;

import org.neuralnetwork.*;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * Neural Network AI trained via Behavior Cloning with experience replay.
 * 
 * Strategy: A rule-based teacher plays optimally, we continuously collect
 * (state -> action) pairs in a replay buffer, and train the NN online.
 * 
 * ============================================================
 * TODO LIST — COMPLETED
 * ============================================================
 * [x] TODO-1: Fix teacher AI data collection — always collect, ball-away -> stay still
 * [x] TODO-2: Fix replay buffer training — train on full buffer every N ticks
 * [x] TODO-6: Fix paddle movement — mutual exclusion in Entity.doPendingMotions()
 * [x] TODO-4: Add state features — time_to_impact, wall_distance, ball_direction
 * [x] TODO-5: Increase network capacity — 9 -> 48 -> 24 -> 3
 * ============================================================
 * REMAINING (not yet implemented):
 * [ ] TODO-3: Better teacher AI (predictive)
 * [ ] TODO-7: Reward shaping
 * [ ] TODO-8: Curriculum learning
 * [ ] TODO-9: Evaluation metrics
 * [ ] TODO-10: Self-play
 * [ ] TODO-11: Weight decay
 * [ ] TODO-12: Hyperparameter tuning
 * ============================================================
 */
public class NNAI {

    private static final String WEIGHTS_FILE = "nnai_weights.ser";
    private static final int REPLAY_SIZE = 10000;
    private static final int TRAIN_EVERY = 10; // Train every tick for faster learning
    private static final int TRAIN_EPOCHS = 10;
    private static final int BATCH_SIZE = 64;
    private static final double LEARNING_RATE = 0.01;
    private static final double MOMENTUM = 0.9;
    private static final int BUFFER_RESET_INTERVAL = 500; // Reset buffer every 500 ticks

    private final GamePanel gamePanel;

    // Neural network: 9 inputs -> 48 hidden (ReLU) -> 24 hidden (ReLU) -> 3 outputs (Softmax)
    // TODO-4: 9 inputs (added time_to_impact, wall_distance, ball_direction)
    // TODO-5: 2 hidden layers for better capacity
    DenseLayer dense1 = new DenseLayer(9, 48);
    ActivationReLU activation1 = new ActivationReLU();
    DenseLayer dense2 = new DenseLayer(48, 24);
    ActivationReLU activation2 = new ActivationReLU();
    DenseLayer dense3 = new DenseLayer(24, 3);
    ActivationSoftmaxLossCategoricalCrossentropy lossActivation = new ActivationSoftmaxLossCategoricalCrossentropy();

    // SGD with momentum optimizer
    OptimizerSGDWithMomentum optimizer = new OptimizerSGDWithMomentum();
    OptimizerSGDWithMomentum optimizer2 = new OptimizerSGDWithMomentum();
    OptimizerSGDWithMomentum optimizer3 = new OptimizerSGDWithMomentum();
    {
        optimizer.learningRate = LEARNING_RATE;
        optimizer.momentum = MOMENTUM;
        optimizer2.learningRate = LEARNING_RATE;
        optimizer2.momentum = MOMENTUM;
        optimizer3.learningRate = LEARNING_RATE;
        optimizer3.momentum = MOMENTUM;
    }

    // Exploration: epsilon-greedy
    private double epsilon = 0.05;
    private static final double EPSILON_MIN = 0.01;

    // Experience replay buffer
    // TODO-4: 9 input features now (was 7)
    private double[][] replayStates = new double[REPLAY_SIZE][9];
    private int[] replayActions = new int[REPLAY_SIZE];
    private int replayCount = 0;
    private int replayHead = 0;

    // Rule-based teacher AI
    private final RuleBasedAI teacher = new RuleBasedAI();

    // Count ticks
    private int tickCount = 0;
    private int totalTrained = 0;
    private int aiScore = 0;
    private int lastAiScore = 0;

    public NNAI(GamePanel gamePanel) {
        this.gamePanel = gamePanel;
        
        // Delete old weights for fresh start
        Path oldWeights = Path.of(WEIGHTS_FILE);
        if (Files.exists(oldWeights)) {
            try { Files.delete(oldWeights); } catch (IOException ignored) {}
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
            oos.writeObject(dense3.weights);
            oos.writeObject(dense3.bias);
            System.out.println("NNAI: Weights saved. Score: " + aiScore + ", trained on " + totalTrained + " samples.");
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
            dense3.weights = (double[][]) ois.readObject();
            dense3.bias = (double[][]) ois.readObject();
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

        // TODO-4: Added time_to_impact, wall_distance, ball_direction
        double timeToImpact = Math.abs(player.x - ball.x) / Math.max(0.1, Math.abs(ball.vX));
        double wallDistance = Math.min(ball.y, GamePanel.GAME_HEIGHT - ball.y - GamePanel.BALL_SIZE);
        double ballDirection = (ball.vY >= 0) ? 1.0 : -1.0;

        double[] input = {
                ball.x / (double) GamePanel.GAME_WIDTH,
                ball.y / (double) GamePanel.GAME_HEIGHT,
                ball.vX / 10.0,
                ball.vY / 10.0,
                player.x / (double) GamePanel.GAME_WIDTH,
                player.y / (double) GamePanel.GAME_HEIGHT,
                relativePos,
                timeToImpact / (double) GamePanel.GAME_WIDTH,  // normalized
                wallDistance / (double) GamePanel.GAME_HEIGHT,  // normalized
                ballDirection
        };

        // ─── Collect data from teacher AI ────────────────────────────
        // TODO-1: Always collect teacher data regardless of ball direction
        // When ball going away, teacher returns 1 (stay still)
        // Use imperfect teacher so NN has something to learn (perfect teacher = NN learns "stay still")
        int teacherAction = teacher.getImperfectAction(ball, player);
        
        // Store in circular replay buffer
        int idx = replayHead % REPLAY_SIZE;
        System.arraycopy(input, 0, replayStates[idx], 0, 9);
        replayActions[idx] = teacherAction;
        replayHead++;
        if (replayCount < REPLAY_SIZE) replayCount++;

        // Reset buffer periodically to avoid overfitting to stale data
        if (replayHead > 0 && replayHead % REPLAY_SIZE == 0) {
            replayCount = 0;
            replayHead = 0;
            System.out.println("NNAI: Buffer reset — starting fresh cycle");
        }

        // ─── Train periodically ──────────────────────────────────────
        if (tickCount % TRAIN_EVERY == 0 && replayCount >= BATCH_SIZE) {
            train();
        }

        // ─── Forward pass through NN (3 layers) ──────────────────────
        double[][] inputArr = new double[][]{input};
        dense1.forward(inputArr);
        activation1.forward(dense1.output);
        dense2.forward(activation1.output);
        activation2.forward(dense2.output);
        dense3.forward(activation2.output);
        lossActivation.activationSoftmax.forward(dense3.output);
        double[][] probs = lossActivation.activationSoftmax.getNormValues(dense3.output);

        // Epsilon-greedy action selection
        int action;
        if (Math.random() < epsilon) {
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
        epsilon = Math.max(EPSILON_MIN, epsilon * 0.999);
    }

    // ─── Online Training with Experience Replay ─────────────────────

    private void train() {
        if (replayCount < BATCH_SIZE) return;

        int batchSize = Math.min(BATCH_SIZE, replayCount);
        Random rand = new Random();
        Integer[] indices = new Integer[replayCount];
        for (int i = 0; i < replayCount; i++) indices[i] = i;
        
        // Shuffle
        for (int i = indices.length - 1; i > 0; i--) {
            int j = rand.nextInt(i + 1);
            Integer tmp = indices[i];
            indices[i] = indices[j];
            indices[j] = tmp;
        }

        for (int epoch = 0; epoch < TRAIN_EPOCHS; epoch++) {
            // Reset gradients for all 3 layers
            dense1.dWeights = null;
            dense1.dBiases = null;
            dense2.dWeights = null;
            dense2.dBiases = null;
            dense3.dWeights = null;
            dense3.dBiases = null;

            for (int b = 0; b < batchSize; b++) {
                int sampleIdx = indices[b];
                int bufIdx = sampleIdx % REPLAY_SIZE;

                // Forward through all 3 layers
                double[][] inputArr = new double[][]{replayStates[bufIdx]};
                dense1.forward(inputArr);
                activation1.forward(dense1.output);
                dense2.forward(activation1.output);
                activation2.forward(dense2.output);
                dense3.forward(activation2.output);
                lossActivation.activationSoftmax.forward(dense3.output);
                lossActivation.output = lossActivation.activationSoftmax.output;

                // Backward: softmax + cross-entropy gradient = output - target
                double[][] delta = new double[1][3];
                int action = replayActions[bufIdx];
                for (int j = 0; j < 3; j++) {
                    double target = (j == action) ? 1.0 : 0.0;
                    delta[0][j] = (lossActivation.output[0][j] - target) / batchSize;
                }
                lossActivation.dInputs = delta;

                // Backprop through all 3 layers (accumulates gradients)
                dense3.backward(lossActivation.dInputs);
                activation2.backward(dense3.dInputs);
                dense2.backward(activation2.dInputs);
                activation1.backward(dense2.dInputs);
                dense1.backward(activation1.dInputs);
            }

            // Apply optimizer to all 3 layers
            optimizer.updateParamsWithMomentum(dense1);
            optimizer2.updateParamsWithMomentum(dense2);
            optimizer3.updateParamsWithMomentum(dense3);

            // Reset gradients
            dense1.resetGradients();
            dense2.resetGradients();
            dense3.resetGradients();

            totalTrained += batchSize;
        }

        if (tickCount % (TRAIN_EVERY * 20) == 0) {
            System.out.printf("NNAI: Trained %d samples, epsilon: %.3f%n", totalTrained, epsilon);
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

            // TODO-1: When ball going away from AI, return stay-still
            // This ensures the NN learns that staying still is correct when ball recedes
            if (ball.vX <= 0) {
                return 1; // Stay still
            }

            // Predict where ball will be at paddle x position
            double timeToPaddle = Math.abs(player.x - ball.x) / Math.max(0.1, Math.abs(ball.vX));
            double predictedY = ballY + ball.vY * timeToPaddle;

            // Handle bounces (reflect off top/bottom walls)
            double h = GamePanel.GAME_HEIGHT;
            while (predictedY < 0 || predictedY > h) {
                if (predictedY < 0) predictedY = -predictedY;
                if (predictedY > h) predictedY = 2 * h - predictedY;
            }

            double diff = predictedY - paddleCenter;
            if (diff < -40) return 0; // Move up
            if (diff > 40) return 2;  // Move down
            return 1; // Stay still
        }

        /**
         * BAD teacher — predicts ball position with large error.
         * NN learns to do BETTER than the teacher by observing its mistakes.
         */
        int getImperfectAction(Ball ball, Player player) {
            double paddleCenter = player.y + GamePanel.PADDLE_HEIGHT / 2.0;
            double ballY = ball.y + GamePanel.BALL_SIZE / 2.0;

            if (ball.vX <= 0) return 1;

            double timeToPaddle = Math.abs(player.x - ball.x) / Math.max(0.1, Math.abs(ball.vX));
            double predictedY = ballY + ball.vY * timeToPaddle;

            // Add LARGE noise — teacher makes big mistakes, NN learns to correct
            predictedY += (Math.random() - 0.5) * 300.0;

            // Handle bounces
            double h = GamePanel.GAME_HEIGHT;
            while (predictedY < 0 || predictedY > h) {
                if (predictedY < 0) predictedY = -predictedY;
                if (predictedY > h) predictedY = 2 * h - predictedY;
            }

            double diff = predictedY - paddleCenter;
            if (diff < -50) return 0;
            if (diff > 50) return 2;
            return 1;
        }
    }
}
