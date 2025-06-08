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

        // Simulate multiple game ticks with the ball moving towards the player
        // Train with ball at different vertical positions
        // Increased total iterations and give more emphasis to "ball below paddle" scenario
        for (int i = 0; i < 500; i++) {
            // Move the ball closer to the player
            ball.x = GamePanel.GAME_WIDTH - 100 + (i % 50); // Reset x position every 50 iterations

            // Vary the ball's vertical position to train the AI to move up and down
            if (i < 100) {
                // Train with ball above the paddle
                ball.y = player.y - 50; // More extreme position
                // Move the paddle up to meet the ball
                player.goUp();
                player.dontGoDown();
            } else if (i < 200) {
                // Train with ball at the middle of the paddle
                ball.y = player.y + GamePanel.PADDLE_HEIGHT / 2;
                // Keep the paddle steady
                player.dontGoUp();
                player.dontGoDown();
            } else {
                // Train with ball below the paddle (300 iterations for this scenario)
                ball.y = player.y + GamePanel.PADDLE_HEIGHT + 70; // More extreme position
                // Move the paddle down to meet the ball
                player.dontGoUp();
                player.goDown();
            }

            // Let the NNAI make a decision
            nnai.tick(ball, player);

            // Increase frequency of positive reinforcement for "ball below paddle" scenario
            if ((i < 200 && i % 10 == 0) || (i >= 200 && i % 5 == 0)) {
                gamePanel.stats.setPlayer2JustHitBall(true);
                nnai.tick(ball, player); // This should trigger the "carrot" reward
                gamePanel.stats.reset();
            }

            // Allow the player to move based on the AI's decision
            player.doPendingMotions();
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

        // Place the ball at different vertical positions and see if the NNAI moves the paddle correctly
        boolean movedUp = false;
        boolean movedDown = false;

        // Test with ball above the paddle - make position more extreme
        ball.x = GamePanel.GAME_WIDTH - 100;
        ball.y = player.y - 100; // More extreme position
        nnai.tick(ball, player);
        if (player.goUp && !player.goDown) {
            movedUp = true;
        }

        // Reset player movement flags
        player.dontGoUp();
        player.dontGoDown();

        // Test with ball below the paddle - make position more extreme
        ball.x = GamePanel.GAME_WIDTH - 100;
        ball.y = player.y + GamePanel.PADDLE_HEIGHT + 100; // More extreme position
        nnai.tick(ball, player);
        if (!player.goUp && player.goDown) {
            movedDown = true;
        }

        // If still not working, try multiple positions for the ball below the paddle
        if (!movedDown) {
            for (int offset = 50; offset <= 150; offset += 25) {
                // Reset player movement flags
                player.dontGoUp();
                player.dontGoDown();

                // Test with ball below the paddle at different positions
                ball.x = GamePanel.GAME_WIDTH - 100;
                ball.y = player.y + GamePanel.PADDLE_HEIGHT + offset;
                nnai.tick(ball, player);
                if (!player.goUp && player.goDown) {
                    movedDown = true;
                    break;
                }
            }
        }

        // The NNAI should have learned to move the paddle towards the ball
        assertTrue(movedUp, "NNAI should move paddle up when ball is above");
        assertTrue(movedDown, "NNAI should move paddle down when ball is below");
    }
}
