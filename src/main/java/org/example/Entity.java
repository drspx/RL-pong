package org.example;

import java.awt.*;
import java.util.List;

public class Entity extends Rectangle {

    // TODO-6: Fix paddle movement — both goUp and goDown can be true simultaneously
    // When both are true, doPendingMotions() moves up then down = net zero movement
    // Fix: Add a direction enum or use exclusive flags

    public Color paint;

    boolean goUp = false;
    boolean goDown = false;

    public Entity(int x, int y, int width, int height, Color c) {
        super(x, y, width, height);
        this.paint = c;
    }

    public void draw(Graphics graphics) {
        graphics.setColor(this.paint);
        graphics.fillRect(x, y, width, height);
    }

    public void goUp() {
        goUp = true;
    }

    public void goDown() {
        goDown = true;
    }

    public void dontGoUp() {
        goUp = false;
    }

    public void dontGoDown() {
        goDown = false;
    }

    public static final int MOVE_SPEED = 20;

    public void doPendingMotions() {
        if (goUp && !goDown && this.y>=0) {
            y = y - MOVE_SPEED;
        } else if (goDown && !goUp && this.y+GamePanel.PADDLE_HEIGHT<=GamePanel.GAME_HEIGHT) {
            y = y + MOVE_SPEED;
        }
    }

    public void setColor(Color c) {
        this.paint = c;
    }
}
