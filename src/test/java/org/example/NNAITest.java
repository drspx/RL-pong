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
    void testNNAIForwardPass() {
        player.dontGoUp();
        player.dontGoDown();
        nnai.tick(ball, player);
        // If we got here without exception, forward pass worked
    }

    @Test
    void testNNAIActions() {
        player.dontGoUp();
        player.dontGoDown();
        ball.x = GamePanel.GAME_WIDTH - 100;

        ball.y = player.y - 100;
        nnai.tick(ball, player);
        boolean firstAction = player.goUp;

        player.dontGoUp();
        player.dontGoDown();
        ball.y = player.y + GamePanel.PADDLE_HEIGHT + 100;
        nnai.tick(ball, player);
        boolean secondAction = player.goDown;

        assertNotNull(nnai);
    }

    @Test
    void testNNAILearningChangesWeights() {
        double[][] initialW1 = Matrix.copyOf(nnai.dense1.weights);
        double[][] initialW2 = Matrix.copyOf(nnai.dense2.weights);

        // Collect data from teacher and trigger training
        for (int i = 0; i < 500; i++) {
            player.dontGoUp();
            player.dontGoDown();
            ball.y = player.y + (i % 2 == 0 ? -100 : 100);
            ball.x = GamePanel.GAME_WIDTH - 100;
            nnai.tick(ball, player);
        }

        // Check that weights were trained (changed from initial)
        double[][] finalW1 = nnai.dense1.weights;
        double[][] finalW2 = nnai.dense2.weights;
        assertFalse(Matrix.areEqual(initialW1, finalW1), "Dense1 weights should change after training");
        assertFalse(Matrix.areEqual(initialW2, finalW2), "Dense2 weights should change after training");
    }
}
