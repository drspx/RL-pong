package org.example;

public class AI {
    /** Simple baseline opponent: follows the ball's current vertical position. */
    public void tick(Ball ball, Player player) {
        double ballCenter = ball.y + ball.height / 2.0;
        double paddleCenter = player.y + player.height / 2.0;
        if (ballCenter < paddleCenter - 8) {
            player.goUp();
            player.dontGoDown();
        } else if (ballCenter > paddleCenter + 8) {
            player.goDown();
            player.dontGoUp();
        } else {
            player.dontGoUp();
            player.dontGoDown();
        }
    }
}
