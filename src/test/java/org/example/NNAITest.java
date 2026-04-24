package org.example;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.neuralnetwork.Matrix;

import java.awt.*;

import static org.junit.jupiter.api.Assertions.*;

class NNAITest {

    private GamePanel gamePanel;
    private NNAI nnai;
    private Player player;
    private Ball ball;

    @BeforeEach
    void setUp() {
        // Create a mock GamePanel
        gamePanel = new GamePanel();
        // Stop the game loop thread so it doesn't interfere with the test
        gamePanel.stop();

        // Create a player for the NNAI to control
        player = new Player(
            GamePanel.GAME_WIDTH - 10, 
            GamePanel.GAME_HEIGHT / 2 - GamePanel.PADDLE_HEIGHT / 2, 
            10, 
            GamePanel.PADDLE_HEIGHT, 
            Color.yellow, 
            gamePanel
        );

        // Create a ball
        ball = new Ball(
            GamePanel.GAME_WIDTH / 2, 
            GamePanel.GAME_HEIGHT / 2, 
            GamePanel.BALL_SIZE, 
            GamePanel.BALL_SIZE, 
            Color.white, 
            1, // Moving right
            0, // No vertical movement
            gamePanel
        );

        // Create the NNAI
        nnai = new NNAI(gamePanel);
    }

    @Test
    void testNNAILearnsToHitBall() {
        // Store initial weights
        double[][] initialWeights1 = Matrix.copyOf(nnai.dense1.weights);
        double[][] initialWeights2 = Matrix.copyOf(nnai.dense2.weights);

        // Train: simulate many independent game scenarios
        // Each iteration is a fresh situation where the AI decides what to do
        for (int i = 0; i < 5000; i++) {
            // Reset player movement flags each iteration
            player.dontGoUp();
            player.dontGoDown();

            // Vary the ball's vertical position to train the AI to move up and down
            int scenario = i % 3;
            if (scenario == 0) {
                // Ball above the paddle (strong signal)
                ball.y = player.y - 120;
            } else if (scenario == 1) {
                // Ball below the paddle (strong signal)
                ball.y = player.y + GamePanel.PADDLE_HEIGHT + 120;
            } else {
                // Ball at the middle of the paddle
                ball.y = player.y + GamePanel.PADDLE_HEIGHT / 2;
            }

            ball.x = GamePanel.GAME_WIDTH - 100;

            // Let the NNAI make a decision
            nnai.tick(ball, player);

            // Actually move the paddle so the relative position changes
            player.doPendingMotions();

            // Reward the AI for moving towards the ball
            double paddleCenter = player.y + GamePanel.PADDLE_HEIGHT / 2.0;
            double relativePos = (ball.y - paddleCenter) / (double) GamePanel.GAME_HEIGHT;
            boolean movedCorrectly = false;

            if (relativePos < -0.02 && player.goUp && !player.goDown) {
                movedCorrectly = true;
            } else if (relativePos > 0.02 && player.goDown && !player.goUp) {
                movedCorrectly = true;
            }

            // Strong reward for correct movement
            if (movedCorrectly) {
                gamePanel.stats.setPlayer2JustHitBall(true);
                nnai.tick(ball, player); // trigger reward
                gamePanel.stats.reset();
            }
        }

        // Get final weights
        double[][] finalWeights1 = nnai.dense1.weights;
        double[][] finalWeights2 = nnai.dense2.weights;

        // Verify that the weights have changed (learning has occurred)
        assertFalse(Matrix.areEqual(initialWeights1, finalWeights1), "Dense1 weights should change after learning");
        assertFalse(Matrix.areEqual(initialWeights2, finalWeights2), "Dense2 weights should change after learning");

        // Now test if the NNAI has learned to hit the ball
        // Reset the player position
        player.y = GamePanel.GAME_HEIGHT / 2 - GamePanel.PADDLE_HEIGHT / 2;

        // Test with ball above the paddle
        boolean movedUp = false;
        ball.x = GamePanel.GAME_WIDTH - 100;
        ball.y = player.y - 100;
        nnai.tick(ball, player);
        if (player.goUp && !player.goDown) {
            movedUp = true;
        }

        // Test with ball below the paddle
        player.dontGoUp();
        player.dontGoDown();
        boolean movedDown = false;
        ball.x = GamePanel.GAME_WIDTH - 100;
        ball.y = player.y + GamePanel.PADDLE_HEIGHT + 100;
        nnai.tick(ball, player);
        if (!player.goUp && player.goDown) {
            movedDown = true;
        }

        // The NNAI should have learned to move the paddle towards the ball
        assertTrue(movedUp, "NNAI should move paddle up when ball is above");
        assertTrue(movedDown, "NNAI should move paddle down when ball is below");
    }
}
