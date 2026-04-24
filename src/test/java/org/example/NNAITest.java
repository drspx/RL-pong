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
        gamePanel = new GamePanel();
        // Stop the game loop thread
        gamePanel.stop();
        try {
            gamePanel.thread.join(1000);
        } catch (InterruptedException e) {
            // ignore
        }

        player = new Player(
            GamePanel.GAME_WIDTH - 10,
            GamePanel.GAME_HEIGHT / 2 - GamePanel.PADDLE_HEIGHT / 2,
            10, GamePanel.PADDLE_HEIGHT,
            Color.yellow, gamePanel
        );

        ball = new Ball(
            GamePanel.GAME_WIDTH / 2, GamePanel.GAME_HEIGHT / 2,
            GamePanel.BALL_SIZE, GamePanel.BALL_SIZE,
            Color.white, 1, 0, gamePanel
        );

        nnai = new NNAI(gamePanel);
    }

    @Test
    void testNNAILearnsToHitBall() {
        // Save initial weights
        double[][] initialW1 = Matrix.copyOf(nnai.dense1.weights);
        double[][] initialW2 = Matrix.copyOf(nnai.dense2.weights);

        // Train: call tick with reward flag set each time
        // The AI will see different ball positions and learn to move correctly
        for (int i = 0; i < 5000; i++) {
            player.dontGoUp();
            player.dontGoDown();

            // Cycle through scenarios: ball above, below, middle
            int scenario = i % 3;
            if (scenario == 0) {
                ball.y = player.y - 100; // above
            } else if (scenario == 1) {
                ball.y = player.y + GamePanel.PADDLE_HEIGHT + 100; // below
            } else {
                ball.y = player.y + GamePanel.PADDLE_HEIGHT / 2; // middle
            }
            ball.x = GamePanel.GAME_WIDTH - 100;

            // tick() will call learn() because we set the flag
            gamePanel.stats.setPlayer2JustHitBall(true);
            nnai.tick(ball, player);
            gamePanel.stats.reset();
        }

        // Verify weights changed
        double[][] finalW1 = nnai.dense1.weights;
        double[][] finalW2 = nnai.dense2.weights;
        assertFalse(Matrix.areEqual(initialW1, finalW1), "Dense1 weights should change");
        assertFalse(Matrix.areEqual(initialW2, finalW2), "Dense2 weights should change");

        // Test: ball above paddle -> should move up
        player.y = GamePanel.GAME_HEIGHT / 2 - GamePanel.PADDLE_HEIGHT / 2;
        player.dontGoUp();
        player.dontGoDown();
        ball.x = GamePanel.GAME_WIDTH - 100;
        ball.y = player.y - 100;
        nnai.tick(ball, player);
        assertTrue(player.goUp && !player.goDown,
            "Should move up when ball is above. goUp=" + player.goUp + " goDown=" + player.goDown
            + " ball.y=" + ball.y + " player.y=" + player.y);

        // Test: ball below paddle -> should move down
        player.dontGoUp();
        player.dontGoDown();
        ball.y = player.y + GamePanel.PADDLE_HEIGHT + 100;
        nnai.tick(ball, player);
        assertTrue(!player.goUp && player.goDown,
            "Should move down when ball is below. goUp=" + player.goUp + " goDown=" + player.goDown
            + " ball.y=" + ball.y + " player.y=" + player.y);
    }
}
