package org.example;

import org.neuralnetwork.*;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Neural Network AI using Policy Gradient (REINFORCE) with dense per-tick rewards.
 * 
 * Strategy: reward each tick based on paddle-to-ball distance, not just round outcome.
 * This gives a continuous learning signal instead of waiting 1000s of ticks for a round end.
 */
public class NNAI {

    private static final String WEIGHTS_FILE = "nnai_weights.ser";
    private static final int SAVE_FREQUENCY = 100;

    private final GamePanel gamePanel;

    // Neural network: 7 inputs -> 8 hidden (ReLU) -> 3 outputs (Softmax)
    DenseLayer dense1 = new DenseLayer(7, 8);
    ActivationReLU activation1 = new ActivationReLU();
    DenseLayer dense2 = new DenseLayer(8, 3);
    ActivationSoftmaxLossCategoricalCrossentropy lossActivation = new ActivationSoftmaxLossCategoricalCrossentropy();

    // Adam optimizer
    OptimizerAdam optimizer = new OptimizerAdam();
    {
        optimizer.learningRate = 0.01;
        optimizer.currentLearningRate = optimizer.learningRate;
    }

    // Policy gradient state — track state/action for each tick
    private double[][] lastInput;
    private double lastPaddleY;   // paddle y before action
    private int lastAction;

    // Exploration: epsilon-greedy
    private double epsilon = 0.2;
    private static final double EPSILON_DECAY = 0.9999;
    private static final double EPSILON_MIN = 0.02;

    private int learningSteps;

    public NNAI(GamePanel gamePanel) {
        this.gamePanel = gamePanel;
        
        // Delete old broken weights — they corrupted 181k steps
        Path oldWeights = Path.of(WEIGHTS_FILE);
        if (Files.exists(oldWeights)) {
            try { Files.delete(oldWeights); } catch (IOException ignored) {}
            System.out.println("NNAI: Deleted old broken weights, starting fresh.");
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
            System.out.println("NNAI: Weights saved after " + learningSteps + " learning steps.");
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
        // Compute input features
        double paddleCenter = player.y + GamePanel.PADDLE_HEIGHT / 2.0;
        double relativePos = (ball.y - paddleCenter) / (double) GamePanel.GAME_HEIGHT;

        double[][] input = {{
                ball.x / (double) GamePanel.GAME_WIDTH,
                ball.y / (double) GamePanel.GAME_HEIGHT,
                ball.vX / 10.0,
                ball.vY / 10.0,
                player.x / (double) GamePanel.GAME_WIDTH,
                player.y / (double) GamePanel.GAME_HEIGHT,
                relativePos
        }};

        // Store state for learning
        lastInput = Matrix.copyOf(input);
        lastPaddleY = player.y;

        // Forward pass
        dense1.forward(input);
        activation1.forward(dense1.output);
        dense2.forward(activation1.output);
        double[][] probs = lossActivation.activationSoftmax.getNormValues(dense2.output);
        double[][] outputCopy = Matrix.copyOf(probs);

        // Epsilon-greedy action selection
        int action;
        if (Math.random() < epsilon) {
            action = (int) (Math.random() * 3);
        } else {
            action = argmax(probs[0]);
        }
        lastAction = action;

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

        // ─── Dense Per-Tick Reward ───────────────────────────────────
        // Reward based on paddle-to-ball distance change
        double newPaddleCenter = player.y + GamePanel.PADDLE_HEIGHT / 2.0;
        double oldDist = Math.abs(lastPaddleY + GamePanel.PADDLE_HEIGHT / 2.0 - ball.y);
        double newDist = Math.abs(newPaddleCenter - ball.y);
        
        // Positive reward for reducing distance, penalty for increasing
        double reward = (oldDist - newDist) / (double) GamePanel.GAME_HEIGHT * 10.0;
        
        // Extra reward for blocking the ball (ball heading toward AI side)
        if (ball.vX > 0) {
            // Ball is coming toward AI — bonus for being close
            double proximity = Math.max(0, 1.0 - (newDist / (double) GamePanel.GAME_HEIGHT));
            reward += proximity * 2.0;
        }

        // ─── Policy Gradient Update ──────────────────────────────────
        // Delta = reward * (target - output) for softmax
        double[][] delta = new double[1][3];
        for (int j = 0; j < 3; j++) {
            double target = (j == lastAction) ? 1.0 : 0.0;
            delta[0][j] = reward * (target - outputCopy[0][j]);
        }

        // Backward using policy gradient pass (no loss correction)
        lossActivation.backwardPolicyGradient(delta);
        dense2.backward(lossActivation.dInputs);
        activation1.backward(dense2.dInputs);
        dense1.backward(activation1.dInputs);

        // Apply Adam optimizer updates
        optimizer.preUpdate();
        optimizer.update(dense1);
        optimizer.update(dense2);
        optimizer.postUpdate();

        learningSteps++;

        // Save periodically
        if (learningSteps % SAVE_FREQUENCY == 0) {
            saveWeights();
        }

        // Decay exploration
        epsilon = Math.max(EPSILON_MIN, epsilon * EPSILON_DECAY);
    }

    private int argmax(double[] arr) {
        int best = 0;
        for (int i = 1; i < arr.length; i++) {
            if (arr[i] > arr[best]) best = i;
        }
        return best;
    }
}
