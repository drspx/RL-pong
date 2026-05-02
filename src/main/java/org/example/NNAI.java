package org.example;

import org.neuralnetwork.*;

import java.io.*;

/**
 * Neural Network AI using Policy Gradient (REINFORCE) with Adam optimizer.
 * 
 * Key changes from original:
 * - Learns at ROUND END (win/loss), not on every ball hit
 * - Uses proper backprop through existing neural network layers
 * - Uses OptimizerAdam for weight updates
 * - Epsilon-greedy exploration
 * - Persists weights between rounds
 */
public class NNAI {

    private static final String WEIGHTS_FILE = "nnai_weights.ser";
    private static final int SAVE_FREQUENCY = 50;

    private final GamePanel gamePanel;

    // Neural network: 7 inputs -> 8 hidden (ReLU) -> 3 outputs (Softmax)
    DenseLayer dense1 = new DenseLayer(7, 8);
    ActivationReLU activation1 = new ActivationReLU();
    DenseLayer dense2 = new DenseLayer(8, 3);
    ActivationSoftmaxLossCategoricalCrossentropy lossActivation = new ActivationSoftmaxLossCategoricalCrossentropy();

    // Adam optimizer — FIXED: now actually used for weight updates
    OptimizerAdam optimizer = new OptimizerAdam();
    {
        optimizer.learningRate = 0.001;
        optimizer.currentLearningRate = optimizer.learningRate;
    }

    // Learning state — track last state/action for policy gradient
    private double[][] lastInput;
    private double[][] lastOutput;
    private int lastAction;
    private boolean aiHitBallThisRound;

    // Exploration: epsilon-greedy, decays over time
    private double epsilon = 0.3;
    private static final double EPSILON_DECAY = 0.9995;
    private static final double EPSILON_MIN = 0.05;

    private int learningSteps;

    public NNAI(GamePanel gamePanel) {
        this.gamePanel = gamePanel;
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

        // Store state for learning at round end
        lastInput = Matrix.copyOf(input);

        // Forward pass
        dense1.forward(input);
        activation1.forward(dense1.output);
        dense2.forward(activation1.output);
        double[][] probs = lossActivation.activationSoftmax.getNormValues(dense2.output);
        lastOutput = Matrix.copyOf(probs);

        // Epsilon-greedy action selection
        int action;
        if (Math.random() < epsilon) {
            // Explore: random action
            action = (int) (Math.random() * 3);
        } else {
            // Exploit: best action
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

        // Track if AI hit the ball this round
        if (gamePanel.stats.didPlayer2JustHitBall()) {
            aiHitBallThisRound = true;
        }

        // Decay exploration
        epsilon = Math.max(EPSILON_MIN, epsilon * EPSILON_DECAY);
    }

    /**
     * Called at the END of each round to learn from the outcome.
     * Uses policy gradient: ∇log π(a|s) * reward
     */
    public void learnFromRound(boolean aiWon, boolean aiLost) {
        if (lastInput == null || lastOutput == null) return;

        // Compute reward based on round outcome
        double reward;
        if (aiWon) {
            reward = 5.0;   // Big reward for winning
        } else if (aiLost) {
            reward = -5.0;  // Big penalty for losing
        } else if (aiHitBallThisRound) {
            reward = 1.0;   // Small reward for keeping ball in play
        } else {
            reward = 0.0;   // No signal — skip learning
        }

        if (reward == 0.0) {
            resetRound();
            return;
        }

        // ── Policy Gradient Backprop ──────────────────────────────────
        // For softmax output, policy gradient delta = reward * (target - output)
        // where target = one-hot for chosen action

        double[][] delta = new double[1][3];
        for (int j = 0; j < 3; j++) {
            double target = (j == lastAction) ? 1.0 : 0.0;
            delta[0][j] = reward * (target - lastOutput[0][j]);
        }

        // Backprop through the network layers in reverse order:
        // lossActivation (softmax) -> dense2 -> activation1 (ReLU) -> dense1

        // Backward through softmax-loss layer
        lossActivation.backward(delta, lastOutput);

        // Backward through dense2
        dense2.backward(lossActivation.dInputs);

        // Backward through ReLU activation
        activation1.backward(dense2.dInputs);

        // Backward through dense1
        dense1.backward(activation1.dInputs);

        // ── Apply Adam optimizer updates ──────────────────────────────
        optimizer.preUpdate();
        optimizer.update(dense1);
        optimizer.update(dense2);
        optimizer.postUpdate();

        learningSteps++;

        // Save periodically
        if (learningSteps % SAVE_FREQUENCY == 0) {
            saveWeights();
        }

        resetRound();
    }

    private void resetRound() {
        lastInput = null;
        lastOutput = null;
        lastAction = -1;
        aiHitBallThisRound = false;
    }

    private int argmax(double[] arr) {
        int best = 0;
        for (int i = 1; i < arr.length; i++) {
            if (arr[i] > arr[best]) best = i;
        }
        return best;
    }
}
