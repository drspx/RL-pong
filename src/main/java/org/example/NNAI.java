package org.example;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

/**
 * Tabular Q-learning controller for the right-hand Pong paddle.
 *
 * The state describes the predicted ball/paddle interception error and how
 * soon the ball will arrive. Rewards are shaped by making progress toward
 * that interception, with a larger reward for a paddle hit and a penalty for
 * letting the ball pass the paddle.
 */
public class NNAI {
    private static final String Q_TABLE_FILE = "nnai_qtable.ser";
    private static final int ERROR_BINS = 17;
    private static final int TIME_BINS = 3;
    private static final int ACTIONS = 3;
    private static final int UP = 0;
    private static final int STAY = 1;
    private static final int DOWN = 2;

    private static final double ALPHA = 0.18;
    private static final double GAMMA = 0.92;
    private static final double EPSILON_START = 0.20;
    private static final double EPSILON_MIN = 0.03;
    private static final double EPSILON_DECAY = 0.9995;
    private static final int PERSIST_EVERY = 5000;

    private final GamePanel gamePanel;
    private final double[][][] qValues = new double[ERROR_BINS][TIME_BINS][ACTIONS];
    private final Random random = new Random();
    private double epsilon = EPSILON_START;
    private int previousErrorBin = -1;
    private int previousTimeBin = -1;
    private int previousAction = STAY;
    private double previousAbsoluteError;
    private long updates;

    public NNAI(GamePanel gamePanel) {
        this.gamePanel = gamePanel;
        initializeUsefulPrior();
        loadWeights();
    }

    /** Give the initially untrained policy a sensible interception bias. */
    private void initializeUsefulPrior() {
        for (int error = 0; error < ERROR_BINS; error++) {
            int signedError = error - ERROR_BINS / 2;
            for (int time = 0; time < TIME_BINS; time++) {
                qValues[error][time][STAY] = 0.02;
                if (signedError < 0) {
                    qValues[error][time][UP] = 0.12;
                    qValues[error][time][DOWN] = -0.08;
                } else if (signedError > 0) {
                    qValues[error][time][DOWN] = 0.12;
                    qValues[error][time][UP] = -0.08;
                }
            }
        }
    }

    /** Called once per game tick before entities move. */
    public void tick(Ball ball, Player player) {
        if (ball.isOut) {
            finishTransition(-1.0);
            return;
        }

        // The ball reports a hit during the previous entity update. Reward it
        // before clearing the transition; the ball is now moving away again.
        if (gamePanel.stats.didPlayer2JustHitBall()) {
            finishTransition(1.0);
        }

        // Only control the right paddle while the ball is travelling toward it.
        if (ball.vX <= 0) {
            clearTransition();
            player.dontGoUp();
            player.dontGoDown();
            return;
        }

        State state = stateFor(ball, player);
        if (previousErrorBin >= 0) {
            double progress = (previousAbsoluteError - state.absoluteError) / GamePanel.PADDLE_HEIGHT;
            double reward = Math.max(-0.25, Math.min(0.25, progress));
            update(previousErrorBin, previousTimeBin, previousAction,
                    reward, state.errorBin, state.timeBin, false);
        }

        int action = random.nextDouble() < epsilon
                ? random.nextInt(ACTIONS)
                : bestAction(state.errorBin, state.timeBin);
        applyAction(action, player);

        previousErrorBin = state.errorBin;
        previousTimeBin = state.timeBin;
        previousAction = action;
        previousAbsoluteError = state.absoluteError;
        epsilon = Math.max(EPSILON_MIN, epsilon * EPSILON_DECAY);
    }

    private State stateFor(Ball ball, Player player) {
        double paddleCenter = player.y + GamePanel.PADDLE_HEIGHT / 2.0;
        double ballCenterY = ball.y + ball.height / 2.0;
        double contactX = player.x - ball.width;
        double framesToContact = Math.max(0.0, (contactX - ball.x) / (ball.vX * 2.0));
        double predictedY = reflectY(ballCenterY + ball.vY * 2.0 * framesToContact);
        double error = predictedY - paddleCenter;
        int errorBin = (int) Math.round(error / 40.0) + ERROR_BINS / 2;
        errorBin = Math.max(0, Math.min(ERROR_BINS - 1, errorBin));
        int timeBin = framesToContact < 15 ? 0 : framesToContact < 50 ? 1 : 2;
        return new State(errorBin, timeBin, Math.abs(error));
    }

    /** Reflect a projected ball center into the playable vertical interval. */
    private double reflectY(double y) {
        double maxY = GamePanel.GAME_HEIGHT - GamePanel.BALL_SIZE / 2.0;
        double period = 2.0 * maxY;
        double folded = y % period;
        if (folded < 0) folded += period;
        return folded <= maxY ? folded : period - folded;
    }

    private void applyAction(int action, Player player) {
        if (action == UP) {
            player.goUp();
            player.dontGoDown();
        } else if (action == DOWN) {
            player.goDown();
            player.dontGoUp();
        } else {
            player.dontGoUp();
            player.dontGoDown();
        }
    }

    private int bestAction(int errorBin, int timeBin) {
        int best = 0;
        for (int action = 1; action < ACTIONS; action++) {
            if (qValues[errorBin][timeBin][action] > qValues[errorBin][timeBin][best]) {
                best = action;
            }
        }
        return best;
    }

    private void finishTransition(double reward) {
        if (previousErrorBin >= 0) {
            update(previousErrorBin, previousTimeBin, previousAction,
                    reward, previousErrorBin, previousTimeBin, true);
        }
        clearTransition();
    }

    private void update(int errorBin, int timeBin, int action, double reward,
                        int nextErrorBin, int nextTimeBin, boolean terminal) {
        double oldValue = qValues[errorBin][timeBin][action];
        double futureValue = terminal ? 0.0 : maxQ(nextErrorBin, nextTimeBin);
        qValues[errorBin][timeBin][action] = oldValue
                + ALPHA * (reward + GAMMA * futureValue - oldValue);
        updates++;
        if (updates % 1000 == 0) {
            System.out.printf("RL AI: %d Q updates, exploration %.3f%n", updates, epsilon);
        }
        if (updates % PERSIST_EVERY == 0) saveWeights();
    }

    private double maxQ(int errorBin, int timeBin) {
        double max = qValues[errorBin][timeBin][0];
        for (int action = 1; action < ACTIONS; action++) {
            max = Math.max(max, qValues[errorBin][timeBin][action]);
        }
        return max;
    }

    private void clearTransition() {
        previousErrorBin = -1;
        previousTimeBin = -1;
    }

    public void saveWeights() {
        Path file = Path.of(Q_TABLE_FILE);
        try (ObjectOutputStream output = new ObjectOutputStream(Files.newOutputStream(file))) {
            output.writeObject(qValues);
            System.out.println("RL AI: saved Q-table after " + updates + " updates.");
        } catch (IOException exception) {
            System.err.println("RL AI: could not save Q-table: " + exception.getMessage());
        }
    }

    private void loadWeights() {
        Path file = Path.of(Q_TABLE_FILE);
        if (!Files.exists(file)) {
            System.out.println("RL AI: no saved Q-table; starting with interception prior.");
            return;
        }
        try (ObjectInputStream input = new ObjectInputStream(Files.newInputStream(file))) {
            Object stored = input.readObject();
            if (!(stored instanceof double[][][])) return;
            double[][][] table = (double[][][]) stored;
            if (table.length != ERROR_BINS) return;
            for (int error = 0; error < ERROR_BINS; error++) {
                if (table[error].length != TIME_BINS) return;
                for (int time = 0; time < TIME_BINS; time++) {
                    if (table[error][time].length != ACTIONS) return;
                    System.arraycopy(table[error][time], 0, qValues[error][time], 0, ACTIONS);
                }
            }
            System.out.println("RL AI: loaded saved Q-table.");
        } catch (IOException | ClassNotFoundException exception) {
            System.err.println("RL AI: could not load Q-table: " + exception.getMessage());
        }
    }

    long getUpdateCount() {
        return updates;
    }

    private static final class State {
        final int errorBin;
        final int timeBin;
        final double absoluteError;

        State(int errorBin, int timeBin, double absoluteError) {
            this.errorBin = errorBin;
            this.timeBin = timeBin;
            this.absoluteError = absoluteError;
        }
    }
}
