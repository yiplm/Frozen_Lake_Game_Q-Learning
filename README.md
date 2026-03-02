# Frozen_Lake_Game_Q-Learning
Frozen Lake Q-Learning Project

This project implements a Q-learning algorithm to solve the Frozen Lake problem using a custom 8x8 grid environment. The agent learns to navigate from a starting point (S) to a goal (G), avoiding ice blocks (H) on the way.

Dependencies

This project requires the following Python libraries:

pygame: A set of Python modules designed for writing video games, used here for creating the user interface and rendering the game.

gymnasium: A toolkit for developing and comparing reinforcement learning algorithms. Used to simulate the Frozen Lake environment.

pandas: A fast, powerful, flexible, and easy-to-use data analysis library. It is used here to store and manage the Q-table.

numpy: A package for scientific computing with Python, used for mathematical operations, particularly in Q-learning updates.

To install the dependencies, run:
pip install pygame gymnasium pandas numpy
Project Description

This project involves training an agent using Q-learning to solve a Frozen Lake game. The grid environment is 8x8, where each cell can be:

F: Ice surface (walkable area).

H: Ice block (non-walkable).

S: Start point.

G: Goal.

Key Components:

Game Environment:
The game uses an 8x8 grid where the agent must move from the start point to the goal while avoiding ice blocks. The user can click on grid cells to place or remove ice blocks, altering the environment for the agent.

Q-Learning Algorithm:
The agent learns to navigate the grid using Q-learning, which uses a Q-table to store the value of state-action pairs. The agent selects actions based on a combination of exploration and exploitation, adjusting its Q-table after each move.

User Interaction:
The user can interact with the game by placing or removing ice blocks on the grid, affecting the path the agent will take.

Training and Testing:
The agent is trained over multiple episodes, where it learns to optimize its path to the goal. The Q-table is updated as the agent explores the environment, and its performance is evaluated after training.

Usage

Run the script in your local environment.

A window will open displaying the 8x8 grid. Click on any grid cell to place or remove ice blocks.

Once the map is ready, press Enter to start the training phase.

The agent will learn to navigate the grid using Q-learning.

The progress of the agent's learning, including the average rewards and success rate, will be displayed both in the console and on the game screen.

Example Output

The game displays progress updates like:

Train ---- episode=1000, epsilon=0.500, ave_successes=0.650 ave_reward=-0.200
Episode 1000: Epsilon 0.500 Avg Success: 0.650 Avg Reward: -0.200
How It Works

Q-learning: The agent uses the Q-learning algorithm to learn the best policy by updating the Q-table after each step.

Exploration vs Exploitation: Initially, the agent explores randomly (higher epsilon), but as it learns, it starts exploiting the best-known actions (lower epsilon).

Environment Updates: After each action, the environment is updated to show the agent's new position, and the Q-table is adjusted based on the received rewards.

Conclusion

This project demonstrates the application of Q-learning to solve pathfinding tasks in dynamic environments. The agent is trained to navigate through a frozen lake, avoiding obstacles and reaching the goal efficiently.

License

This project is licensed under the MIT License.
