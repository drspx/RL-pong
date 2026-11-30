package org.example;

import javax.swing.*;
import java.awt.*;
import java.awt.event.KeyAdapter;
import java.awt.event.KeyEvent;

public class GameFrame extends JFrame {
    private GamePanel gamePanel;

    public void bootUp() {
        gamePanel = new GamePanel();
        add(gamePanel);
        setTitle("RL Pong");
        setBackground(Color.BLACK);
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setResizable(false);
        pack();
        setLocationRelativeTo(null);
        setVisible(true);

        addWindowListener(new java.awt.event.WindowAdapter() {
            @Override
            public void windowClosing(java.awt.event.WindowEvent event) {
                gamePanel.stop();
                if (gamePanel.nnai != null) {
                    gamePanel.nnai.saveWeights();
                }
            }
        });

        addKeyListener(new KeyAdapter() {
            @Override
            public void keyPressed(KeyEvent event) {
                if (event.getKeyChar() == 's') {
                    gamePanel.nnai.saveWeights();
                }
            }
        });
    }
}
