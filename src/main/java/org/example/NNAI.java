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
 * TODO LIST — Features to implement to make AI actually play pong
 * ============================================================
 * 
 * [CRITICAL] TODO-1: Fix teacher AI data collection
 *   - Teacher only generates data when ball.vX > 0 (ball coming toward AI)
 *   - NN never learns what to do when ball is going away
 *   - Fix: Always collect teacher data. When ball.vX <= 0, teacher returns 1 (stay still)
 *   - This ensures the NN sees ALL game states, not just when ball approaches
 * 
 * [CRITICAL] TODO-2: Fix replay buffer training to NOT overwrite weights
 *   - Currently trains on replay buffer every 25 ticks, overwriting weights each time
 *   - Need to accumulate training across multiple collection phases
 *   - Fix: Train on the FULL replay buffer only after collecting enough data
 *   - Or: Use a separate offline trainer that runs periodically
 * 
 * [CRITICAL] TODO-3: Add teacher AI that actually plays well
 *   - Current teacher predicts ball position with simple bounce math
 *   - Teacher doesn't account for paddle movement, ball speed changes on hit
 *   - Fix: Implement a proper predictive AI teacher that simulates bounces
 *   - Consider: Use the existing AI.java as a starting point
 * 
 * [HIGH] TODO-4: Add state features that help the NN
 *   - Current: ball.x, ball.y, ball.vx, ball.vy, paddle.x, paddle.y, relative_pos
 *   - Missing: time-to-impact (how long until ball reaches paddle)
 *   - Missing: ball distance to nearest wall (y)
 *   - Missing: whether ball has bounced (track bounces)
 *   - Fix: Add time_to_impact = (paddle.x - ball.x) / max(0.1, abs(ball.vx))
 *   - Fix: Add wall_distance = min(ball.y, GAME_HEIGHT - ball.y)
 *   - Fix: Add ball_direction = sign(ball.vY) (up/down)
 * 
 * [HIGH] TODO-5: Increase network capacity
 *   - Current: 7 -> 24 -> 3 (too small for pong)
 *   - Fix: Try 7 -> 48 -> 24 -> 3 (two hidden layers)
 *   - Or: 7 -> 64 -> 32 -> 3
 *   - Need: Add a second DenseLayer + ActivationReLU between dense1 and dense2
 * 
 * [HIGH] TODO-6: Fix paddle movement — both goUp and goDown can be true
 *   - Entity.doPendingMotions() checks goUp and goDown independently
 *   - If both are true, paddle cancels itself out (moves up then down)
 *   - Fix: Add mutual exclusion — if goUp is true, dontGoDown must be called first
 * 
 * [MEDIUM] TODO-7: Add reward shaping for better learning
 *   - Currently only collects teacher actions, no reward signal
 *   - Add: Distance-based reward — reward NN when it predicts close to teacher
 *   - Add: Velocity-based reward — reward when paddle velocity matches needed velocity
 *   - Use: Combine behavior cloning loss with a small reward bonus
 * 
 * [MEDIUM] TODO-8: Add curriculum learning
 *   - Start ball slow, increase speed over time
 *   - Fix: Add a ball_speed multiplier that increases every 1000 ticks
 *   - This lets the NN learn simple cases first, then harder ones
 * 
 * [MEDIUM] TODO-9: Add evaluation metrics
 *   - Track: NN accuracy vs teacher (how often does NN predict same action as teacher)
 *   - Track: AI score vs player score over time
 *   - Track: Average paddle-to-ball distance
 *   - Print these metrics every 1000 ticks
 * 
 * [LOW] TODO-10: Add self-play / adversarial training
 *   - After NN learns from teacher, have it play against itself
 *   - Track wins/losses to measure improvement
 *   - Consider: Gradually make teacher worse as NN gets better
 * 
 * [LOW] TODO-11: Add weight decay / regularization
 *   - Prevent overfitting to teacher behavior
 *   - Add L2 regularization to loss function
 *   - Or: Add dropout during training (randomly zero neurons)
 * 
 * [LOW] TODO-12: Add hyperparameter tuning
 *   - Try different learning rates: 0.001, 0.005, 0.01, 0.05
 *   - Try different batch sizes: 16, 32, 64, 128
 *   - Try different momentum values: 0.8, 0.9, 0.95
 *   - Log loss over time to find best config
 * 
 * ============================================================
 * PRIORITY ORDER: TODO-1 > TODO-2 > TODO-6 > TODO-4 > TODO-5
 * ============================================================
 */
public class NNAI {

    private static final String WEIGHTS_FILE = "nnai_weights.ser";
    private static final int REPLAY_SIZE = 10000;
    private static final int TRAIN_EVERY = 25; // Train more frequently
    private static final int TRAIN_EPOCHS = 15;
    private static final int BATCH_SIZE = 64;
    private static final double LEARNING_RATE = 0.005;
    private static final double MOMENTUM = 0.9;

    private final GamePanel gamePanel;

    // Neural network: 7 inputs -> 24 hidden (ReLU) -> 3 outputs (Softmax)
    DenseLayer dense1 = new DenseLayer(7, 24);
    ActivationReLU activation1 = new ActivationReLU();
    DenseLayer dense2 = new DenseLayer(24, 3);
    ActivationSoftmaxLossCategoricalCrossentropy lossActivation = new ActivationSoftmaxLossCategoricalCrossentropy();

    // SGD with momentum optimizer
    OptimizerSGDWithMomentum optimizer = new OptimizerSGDWithMomentum();
    {
        optimizer.learningRate = LEARNING_RATE;
        optimizer.momentum = MOMENTUM;
    }

    // Exploration: epsilon-greedy
    private double epsilon = 0.05;
    private static final double EPSILON_MIN = 0.01;

    // Experience replay buffer
    private double[][] replayStates = new double[REPLAY_SIZE][7];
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
        
        // Delete old broken weights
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
        // Only collect when ball is coming toward AI — when ball goes away, teacher stays still
        int teacherAction = teacher.getAction(ball, player);
        
        // Store in circular replay buffer
        int idx = replayHead % REPLAY_SIZE;
        System.arraycopy(input, 0, replayStates[idx], 0, 7);
        replayActions[idx] = teacherAction;
        replayHead++;
        if (replayCount < REPLAY_SIZE) replayCount++;

        // ─── Train periodically ──────────────────────────────────────
        if (tickCount % TRAIN_EVERY == 0 && replayCount >= BATCH_SIZE) {
            train();
        }

        // ─── Forward pass through NN ─────────────────────────────────
        double[][] inputArr = new double[][]{input};
        dense1.forward(inputArr);
        activation1.forward(dense1.output);
        dense2.forward(activation1.output);
        lossActivation.activationSoftmax.forward(dense2.output);
        double[][] probs = lossActivation.activationSoftmax.getNormValues(dense2.output);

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
            // Reset gradients
            dense1.dWeights = null;
            dense1.dBiases = null;
            dense2.dWeights = null;
            dense2.dBiases = null;

            for (int b = 0; b < batchSize; b++) {
                int sampleIdx = indices[b];
                int bufIdx = sampleIdx % REPLAY_SIZE;

                // Forward
                double[][] inputArr = new double[][]{replayStates[bufIdx]};
                dense1.forward(inputArr);
                activation1.forward(dense1.output);
                dense2.forward(activation1.output);
                lossActivation.activationSoftmax.forward(dense2.output);
                lossActivation.output = lossActivation.activationSoftmax.output;

                // Backward: softmax + cross-entropy gradient = output - target
                double[][] delta = new double[1][3];
                int action = replayActions[bufIdx];
                for (int j = 0; j < 3; j++) {
                    double target = (j == action) ? 1.0 : 0.0;
                    delta[0][j] = (lossActivation.output[0][j] - target) / batchSize;
                }
                lossActivation.dInputs = delta;

                // Backprop through layers (accumulates gradients)
                dense2.backward(lossActivation.dInputs);
                activation1.backward(dense2.dInputs);
                dense1.backward(activation1.dInputs);
            }

            // Apply optimizer
            optimizer.updateParamsWithMomentum(dense1);
            optimizer.updateParamsWithMomentum(dense2);

            // Reset gradients
            dense1.resetGradients();
            dense2.resetGradients();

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
            if (diff < -8) return 0; // Move up
            if (diff > 8) return 2;  // Move down
            return 1; // Stay still
        }
    }
}
