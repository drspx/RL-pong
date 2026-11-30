package org.example;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.awt.*;

import static org.junit.jupiter.api.Assertions.*;

class NNAITest {
    private GamePanel gamePanel;
    private NNAI learner;
    private Player player;
    private Ball ball;

    @BeforeEach
    void setUp() {
        gamePanel = new GamePanel();
        gamePanel.stop();
        try {
            gamePanel.thread.join(1000);
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
        }
        player = new Player(GamePanel.GAME_WIDTH - 10,
                GamePanel.GAME_HEIGHT / 2 - GamePanel.PADDLE_HEIGHT / 2,
                10, GamePanel.PADDLE_HEIGHT, Color.yellow, gamePanel);
        ball = new Ball(GamePanel.GAME_WIDTH - 200, GamePanel.GAME_HEIGHT / 2,
                GamePanel.BALL_SIZE, GamePanel.BALL_SIZE, Color.white, 1, 0, gamePanel);
        learner = new NNAI(gamePanel);
    }

    @Test
    void choosesTowardPredictedIntercept() {
        player.y = 250;
        ball.y = 500;
        learner.tick(ball, player);
        assertTrue(player.goDown);
        assertFalse(player.goUp);
    }

    @Test
    void learnsFromPaddleHit() {
        learner.tick(ball, player);
        long before = learner.getUpdateCount();
        gamePanel.stats.setPlayer2JustHitBall(true);
        ball.vX = -1;
        learner.tick(ball, player);
        assertTrue(learner.getUpdateCount() > before);
    }
}
