package org.example;

import org.neuralnetwork.*;

import java.io.*;

public class NNAI {

    // Constants
    private static final String WEIGHTS_FILE = "nnai_weights.ser";
    private static final int SAVE_FREQUENCY = 50; // Save weights every 50 learning iterations

    // Game reference
    private final GamePanel gamePanel;

    // Neural network layers and components
    // Increased input size to 7 to include the relative position feature
    DenseLayer dense1 = new DenseLayer(7, 8);
    ActivationReLU activation1 = new ActivationReLU();
    DenseLayer dense2 = new DenseLayer(8, 3);
    ActivationSoftmaxLossCategoricalCrossentropy lossActivation = new ActivationSoftmaxLossCategoricalCrossentropy();

    // Create Adam optimizer with significantly increased learning rate for faster learning
    OptimizerAdam optimizerAdam = new OptimizerAdam();
    {
        // Initialize with much higher learning rate for faster convergence
        optimizerAdam.learningRate = 0.05;
        optimizerAdam.currentLearningRate = optimizerAdam.learningRate;
    }

    // Learning state variables
    private int learningIterations = 0;
    private double[][] lastInput;
    private double[][] lastOutput;
    private int lastAction;

    public NNAI(GamePanel gamePanel) {
        this.gamePanel = gamePanel;
        loadWeights(); // Try to load saved weights when creating a new NNAI instance
    }

    /**
     * Saves the neural network weights to a file for persistence across game sessions.
     * This allows the AI to continue learning from where it left off.
     */
    public void saveWeights() {
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(WEIGHTS_FILE))) {
            // Save the weights and biases of both layers
            oos.writeObject(dense1.weights);
            oos.writeObject(dense1.bias);
            oos.writeObject(dense2.weights);
            oos.writeObject(dense2.bias);
            System.out.println("Neural network weights saved successfully.");
        } catch (IOException e) {
            System.err.println("Error saving neural network weights: " + e.getMessage());
        }
    }

    /**
     * Loads the neural network weights from a file if it exists.
     * This allows the AI to continue learning from where it left off.
     */
    @SuppressWarnings("unchecked")
    private void loadWeights() {
        File file = new File(WEIGHTS_FILE);
        if (!file.exists()) {
            System.out.println("No saved weights found. Starting with random weights.");
            return;
        }

        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(file))) {
            // Load the weights and biases of both layers
            dense1.weights = (double[][]) ois.readObject();
            dense1.bias = (double[][]) ois.readObject();
            dense2.weights = (double[][]) ois.readObject();
            dense2.bias = (double[][]) ois.readObject();
            System.out.println("Neural network weights loaded successfully.");
        } catch (IOException | ClassNotFoundException e) {
            System.err.println("Error loading neural network weights: " + e.getMessage());
            // If loading fails, we'll just use the randomly initialized weights
        }
    }

    public void tick(Ball ball, Player player) {
        // Calculate relative position of ball to paddle (positive if ball is below paddle center)
        double paddleCenter = player.y + GamePanel.PADDLE_HEIGHT / 2.0;
        double relativePosition = (ball.y - paddleCenter) / (double) GamePanel.GAME_HEIGHT;

        // Prepare input features
        double[][] input = {{
                ball.x / (double) GamePanel.GAME_WIDTH,
                ball.y / (double) GamePanel.GAME_HEIGHT,
                ball.vX / 10.0,
                ball.vY / 10.0,
                player.x / (double) GamePanel.GAME_WIDTH,
                player.y / (double) GamePanel.GAME_HEIGHT,
                relativePosition}};

        // Store the input for learning
        lastInput = Matrix.copyOf(input);

        // Forward pass (inference only)
        dense1.forward(input);
        activation1.forward(dense1.output);
        dense2.forward(activation1.output);
        double[][] normValues = lossActivation.activationSoftmax.getNormValues(dense2.output);

        // Store the output probabilities
        lastOutput = Matrix.copyOf(normValues);

        // Choose action based on highest probability
        int argmax = Tools.argmax(normValues[0]);
        lastAction = argmax;

        // Apply the chosen action to the player
        if (argmax == 0) {
            player.goUp();
            player.dontGoDown();
        }
        else if (argmax == 1) {
            player.dontGoUp();
            player.dontGoDown();
        }
        else if (argmax == 2) {
            player.goDown();
            player.dontGoUp();
        }

        // For debugging
        System.out.println("Ball relative position: " + relativePosition + 
                           ", Action: " + (argmax == 0 ? "UP" : argmax == 1 ? "STAY" : "DOWN"));

        // Check if we need to apply reinforcement learning
        if (gamePanel.stats.didPlayer2JustHitBall()) {
            // Positive reinforcement - the AI hit the ball
            learn(true);
        } 
        else if (gamePanel.stats.player1WonLastRound) {
            // Negative reinforcement - the AI missed the ball
            learn(false);
        }
    }

    // Learning iterations counter is now defined at the top of the class

    /**
     * Apply reinforcement learning based on the outcome
     * @param positive true for reward, false for penalty
     */
    private void learn(boolean positive) {
        if (lastInput == null || lastOutput == null) {
            return;
        }

        // Create target output based on the action taken
        double[][] targetOutput = new double[1][3];

        if (positive) {
            // Reward: strengthen the chosen action
            targetOutput[0][0] = lastAction == 0 ? 1.0 : 0.0;
            targetOutput[0][1] = lastAction == 1 ? 1.0 : 0.0;
            targetOutput[0][2] = lastAction == 2 ? 1.0 : 0.0;
        } else {
            // Penalty: discourage the action that led to failure
            targetOutput[0][0] = lastAction == 0 ? 0.0 : 1.0;
            targetOutput[0][1] = lastAction == 1 ? 0.0 : 1.0;
            targetOutput[0][2] = lastAction == 2 ? 0.0 : 1.0;
        }

        // Backward pass with the target output
        lossActivation.forward(dense2.output, targetOutput);
        lossActivation.backward(lossActivation.output, targetOutput);
        dense2.backward(lossActivation.dInputs);
        activation1.backward(dense2.dInputs);
        dense1.backward(activation1.dInputs);

        // Apply Adam optimizer using real gradients from backprop
        optimizerAdam.preUpdate();
        optimizerAdam.update(dense1);
        optimizerAdam.update(dense2);
        optimizerAdam.postUpdate();

        // Increment learning iterations counter
        learningIterations++;

        // Periodically save weights to persist learning
        if (learningIterations % SAVE_FREQUENCY == 0) {
            saveWeights();
        }

        // Save weights immediately on negative reinforcement (game over)
        if (!positive) {
            saveWeights();
        }

        // Reset for next learning cycle
        lastInput = null;
        lastOutput = null;
    }

}
