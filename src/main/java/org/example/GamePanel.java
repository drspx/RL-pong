package org.example;

import javax.swing.*;
import java.awt.*;
import java.awt.event.KeyEvent;
import java.awt.event.KeyListener;
import java.util.ArrayList;
import java.util.List;

public class GamePanel extends JPanel implements Runnable {

    static final int GAME_WIDTH = 1000;
    static final int GAME_HEIGHT = 700;
    static final Dimension DIMENSION = new Dimension(GAME_WIDTH, GAME_HEIGHT);
    private static final int PADDLE_WIDTH = 10;
    public static final int PADDLE_HEIGHT = 100;
    public static final int BALL_SIZE = 10;

    public Thread thread;
    public Player player1;
    public Player player2;
    public Ball ball;

    private List<Entity> entities = new ArrayList<>();
    public static boolean gameOver = false;
    public volatile boolean running = true;

    private final boolean isAIPlaying = true;
    private final AI ai = new AI();
    final NNAI nnai = new NNAI(this);

    private int player1Score = 0;
    private int player2Score = 0;

    private boolean doubleTime = false;
    private boolean tripleTime = false;

    public PlayerStats stats = new PlayerStats();

    public GamePanel() {
        newEntities();
        setFocusable(true);
        addKeyListener(new KeyAdapterImpl());
        setPreferredSize(DIMENSION);
        thread = new Thread(this, "pong-game-loop");
        thread.setDaemon(true);
        thread.start();
    }

    private void newEntities() {
        entities = new ArrayList<>();
        gameOver = false;
        stats.reset();

        player1 = new Player(0, GAME_HEIGHT / 2 - PADDLE_HEIGHT / 2,
                PADDLE_WIDTH, PADDLE_HEIGHT, Color.red, this);
        player2 = new Player(GAME_WIDTH - PADDLE_WIDTH, GAME_HEIGHT / 2 - PADDLE_HEIGHT / 2,
                PADDLE_WIDTH, PADDLE_HEIGHT, Color.yellow, this);
        entities.add(player1);
        entities.add(player2);

        ball = new Ball(GAME_WIDTH / 2, GAME_HEIGHT / 2, BALL_SIZE, BALL_SIZE,
                Color.white, Math.random() > 0.5 ? 1 : -1,
                Math.random() > 0.5 ? 1 : -1, this);
        entities.add(ball);
    }

    private void newEntitiesTest() {
        entities = new ArrayList<>();
        gameOver = false;
        player1 = new Player(0, GAME_HEIGHT / 2 - PADDLE_HEIGHT / 2,
                PADDLE_WIDTH, PADDLE_HEIGHT, Color.red, this);
        player2 = new Player(GAME_WIDTH - PADDLE_WIDTH, GAME_HEIGHT / 2 - PADDLE_HEIGHT / 2,
                PADDLE_WIDTH, PADDLE_HEIGHT, Color.yellow, this);
        entities.add(player1);
        entities.add(player2);
        for (int i = 0; i < 10; i++) {
            int y = GAME_HEIGHT / 10 * i;
            entities.add(new Ball(GAME_WIDTH / 2, y, BALL_SIZE, BALL_SIZE,
                    Color.white, 1, 0, this));
        }
    }

    @Override
    public void run() {
        while (running) {
            long started = System.currentTimeMillis();
            tick();
            long targetDelay = tripleTime ? 0 : doubleTime ? 1 : 20;
            long remaining = targetDelay - (System.currentTimeMillis() - started);
            if (remaining > 0) {
                try {
                    Thread.sleep(remaining);
                } catch (InterruptedException exception) {
                    Thread.currentThread().interrupt();
                    return;
                }
            } else if (targetDelay == 0) {
                Thread.yield();
            }
        }
    }

    public void stop() {
        running = false;
        if (thread != null) thread.interrupt();
    }

    private void tick() {
        if (ball.isOut) {
            gameOver = true;
            player1.setColor(Color.white);
            player2.setColor(Color.white);
        }

        // Let the learner observe terminal misses before the next rally starts.
        if (isAIPlaying) {
            ai.tick(ball, player1);
            nnai.tick(ball, player2);
        }

        if (!gameOver) {
            moveEntities();
        } else {
            setScore();
            newEntities();
        }
        repaint();
    }

    private void setScore() {
        if (ball.isOut && ball.x > GAME_WIDTH / 2) {
            player1Score++;
            stats.player1WonLastRound = true;
            stats.player2WonLastRound = false;
        } else if (ball.isOut && ball.x < GAME_WIDTH / 2) {
            player2Score++;
            stats.player1WonLastRound = false;
            stats.player2WonLastRound = true;
        } else {
            stats.player1WonLastRound = false;
            stats.player2WonLastRound = false;
        }
        System.out.println("player1:" + player1Score + " player2:" + player2Score);
    }

    private void moveEntities() {
        for (Entity entity : entities) entity.doPendingMotions();
    }

    @Override
    protected void paintComponent(Graphics graphics) {
        super.paintComponent(graphics);
        graphics.setColor(Color.BLACK);
        graphics.fillRect(0, 0, getWidth(), getHeight());
        for (Entity entity : entities) entity.draw(graphics);
        Toolkit.getDefaultToolkit().sync();
    }

    private class KeyAdapterImpl implements KeyListener {
        @Override
        public void keyTyped(KeyEvent event) {
            if (event.getKeyChar() == 27) System.exit(0);
            if (event.getKeyChar() == 'r') newEntities();
            if (event.getKeyChar() == 't') newEntitiesTest();
            if (event.getKeyChar() == 'g') tripleTime = !tripleTime;
            if (event.getKeyChar() == 's') nnai.saveWeights();
        }

        @Override
        public void keyPressed(KeyEvent event) {
            if (event.getKeyChar() == 'a') player1.goUp();
            if (event.getKeyChar() == 'z') player1.goDown();
            if (event.getKeyChar() == '6') player2.goUp();
            if (event.getKeyChar() == '3') player2.goDown();
            if (event.getKeyChar() == 'f') doubleTime = true;
        }

        @Override
        public void keyReleased(KeyEvent event) {
            if (event.getKeyChar() == 'a') player1.dontGoUp();
            if (event.getKeyChar() == 'z') player1.dontGoDown();
            if (event.getKeyChar() == '6') player2.dontGoUp();
            if (event.getKeyChar() == '3') player2.dontGoDown();
            if (event.getKeyChar() == 'f') doubleTime = false;
        }
    }
}
