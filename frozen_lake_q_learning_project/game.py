import os
import time
import numpy as np
import pygame
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import pandas as pd

# 初始化 Pygame
pygame.init()

# 设置窗口和格子大小
window_size = 600  # 保持窗口宽度为 600
tile_size = 75
grid_size = 8

# 设置窗口的高度
window_height = 600 # 保持游戏区域高度不变，但增加总窗口高度
game_area_height = 520  # 游戏区域的高度
text_area_height = window_height - game_area_height  # 文本区域的高度

# 加载图像
background_image = pygame.image.load('/Users/yiplimin/Documents/AI-Projects/frozen_lake_q_learning_project/bg.png')
background_image = pygame.transform.scale(background_image, (window_size, game_area_height))

start_image = pygame.image.load('/Users/yiplimin/Documents/AI-Projects/frozen_lake_q_learning_project/start.png')
start_image = pygame.transform.scale(start_image, (tile_size, tile_size))

end_image = pygame.image.load('/Users/yiplimin/Documents/AI-Projects/frozen_lake_q_learning_project/end.png')
end_image = pygame.transform.scale(end_image, (tile_size, tile_size))

ice_image = pygame.image.load('/Users/yiplimin/Documents/AI-Projects/frozen_lake_q_learning_project/ice.png')
ice_image = pygame.transform.scale(ice_image, (tile_size, tile_size))

# 创建显示窗口
screen = pygame.display.set_mode((window_size, window_height))
pygame.display.set_caption("Frozen Lake Game - Select Ice Block")

# 颜色设置
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# 定义格子状态
FLOOR = 'F'  # 冰面
ICE_BLOCK = 'H'  # 冰块
START = 'S'  # 起点
GOAL = 'G'  # 目标

# 创建一个 8x8 的地图，默认所有格子是冰面
def create_custom_map():
    desc = [['F' for _ in range(grid_size)] for _ in range(grid_size)]
    desc[0][0] = START  # 起点
    desc[7][7] = GOAL   # 目标
    return desc

# 绘制地图的函数
def draw_map(desc):
    # 绘制背景
    screen.blit(background_image, (0, 0))  # 使用背景图像
    
    for row in range(grid_size):
        for col in range(grid_size):
            x = col * tile_size
            y = row * tile_size
            if desc[row][col] == FLOOR:
                pygame.draw.rect(screen, WHITE, (x, y, tile_size, tile_size))  # 冰面用白色
            elif desc[row][col] == ICE_BLOCK:
                screen.blit(ice_image, (x, y))  # 放置冰块图像
            elif desc[row][col] == START:
                screen.blit(start_image, (x, y))  # 放置起点图像
            elif desc[row][col] == GOAL:
                screen.blit(end_image, (x, y))  # 放置目标图像
            pygame.draw.rect(screen, (0, 0, 0), (x, y, tile_size, tile_size), 2)  # 绘制格子边框

    pygame.display.flip()

# 获取用户点击的位置
def get_clicked_position():
    x, y = pygame.mouse.get_pos()
    row = y // tile_size
    col = x // tile_size
    return row, col

# 获取用户确认地图配置
def get_user_confirmation():
    font = pygame.font.SysFont("Arial", 16)
    text = font.render("Press ENTER to start the game!", True, (0, 0, 0))
    screen.blit(text, (window_size // 2 - text.get_width() // 2, game_area_height + 10))  # 在文本区域中显示

    pygame.display.flip()
    waiting_for_confirmation = True
    while waiting_for_confirmation:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    waiting_for_confirmation = False
                    return True
    return False

# 用于打印消息的函数
def print_to_screen(text, color=BLACK, y_offset=0):
    font = pygame.font.SysFont("Arial", 16)
    text_surface = font.render(text, True, color)

    # 为消息添加背景，使其不会被其他图形覆盖
    text_background = pygame.Surface((text_surface.get_width() + 10, text_surface.get_height() + 10))
    text_background.set_alpha(200)  # 设置背景透明度
    text_background.fill(WHITE)  # 设置背景颜色
    screen.blit(text_background, (10, game_area_height + y_offset))  # 绘制背景
    screen.blit(text_surface, (15, game_area_height + y_offset + 5))  # 绘制文本
    pygame.display.flip()

# 初始化 Q-Learning 类
class Q_Learning(object):
    def __init__(self, env1, env2):
        self.max_epsilon = 1
        self.min_epsilon = 0.05
        self.epsilon = self.max_epsilon

        self.episodes = 2000
        self.env = env1
        self.env_test = env2

        self.alpha = 0.5    # 学习率
        self.gamma = 0.95   # 折扣因子
        self.q_table_csv = "./Qlearning_q_table_{}x{}.csv".format(self.env.observation_space.n, self.env.action_space.n)

        self.q_table = pd.DataFrame(
            np.zeros((self.env.observation_space.n, self.env.action_space.n)),
            index=range(0, self.env.observation_space.n),
            columns=range(0, self.env.action_space.n))
        print(' -------- init. qtable： \n', self.q_table)

    # 根据greedy策略选择action
    def select_action(self, state, greedy=False):
        e = np.random.uniform()
        if (e < self.epsilon or (self.q_table.iloc[state]==0).all()) and not greedy:
            action = self.env.action_space.sample()         # 在动作空间中随机采样
        else:
            action = self.q_table.iloc[state].idxmax()
        return action

    def update_q_table(self, state, action, reward, next_state):
        q = self.q_table.iloc[state, action]
        # 根据Q-learning算法的更新状态价值函数，方程（3）
        q_new = q + self.alpha * (reward + self.gamma * self.q_table.iloc[next_state].max() - q)
        self.q_table.iloc[state, action] = q_new

    def epsilon_decay(self, episode):
        a = 7.5
        epsilon = self.min_epsilon + (self.max_epsilon - self.min_epsilon) * np.exp(-a * episode / self.episodes)
        return epsilon

    def train(self):
        for episode in range(self.episodes):
            rewards, successes = [], []

            observation, infor = self.env.reset()
            for step in range(999):
                action = self.select_action(observation)
                observation_new, reward, terminated, truncated, info = self.env.step(action)

                success = reward
                done = terminated or truncated
                if done and reward == 0:
                    reward = -1

                successes.append(success)
                rewards.append(reward)

                self.update_q_table(observation, action, reward, observation_new)
                observation = observation_new

                if done:
                    self.epsilon = self.epsilon_decay(episode)
                    break

            ave_reward = sum(rewards) / len(rewards)
            ave_successes = sum(successes) / len(successes)
            if episode % 1000 == 0:
                print(' Train ---- episode={}, epsilon={:.3f}, ave_successes={:.3f} ave_reward={:.3f} '.format(episode, self.epsilon, ave_successes, ave_reward))
                print_to_screen(f"Episode {episode}: Epsilon {self.epsilon:.3f} Avg Success: {ave_successes:.3f} Avg Reward: {ave_reward:.3f}", y_offset=-30)

        # save csv
        self.q_table.to_csv(self.q_table_csv, index=False)

    def test(self):
        if os.path.exists(self.q_table_csv):
            self.q_table = pd.read_csv(self.q_table_csv, header=0, dtype=np.float64)
            print(' ---- read q_table: \n', self.q_table)

            observation, info = self.env_test.reset()
            time.sleep(1)

            step_num = -1
            done = False

            while not done:
                step_num += 1

                action = self.select_action(observation, True)
                observation_new, reward, terminated, truncated, info = self.env_test.step(int(action))
                done = terminated or truncated
                observation = observation_new
                print(f' Test ---- step_num, action, reward, observation: {step_num}, {action}, {reward}, {observation}')
                print_to_screen(f"Step {step_num}: Action {action}, Reward {reward:.3f}", y_offset=-60)
                time.sleep(0.5)

        self.env_test.close()


# 主程序
if __name__ == "__main__":
    # 创建初始地图
    custom_map = [['F' for _ in range(8)] for _ in range(8)]  # 8x8 的冰面
    custom_map[0][0] = 'S'  # 起点
    custom_map[7][7] = 'G'  # 目标

    # 游戏主循环，允许用户点击选择冰块位置
    running = True
    while running:
        draw_map(custom_map)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                row, col = get_clicked_position()
                if custom_map[row][col] == 'F':  # 只有空冰面才可以放冰块
                    custom_map[row][col] = 'H'
                elif custom_map[row][col] == 'H':  # 取消冰块
                    custom_map[row][col] = 'F'
        
        # 等待用户确认地图配置
        if pygame.key.get_pressed()[pygame.K_RETURN]:  # 按回车键开始游戏
            running = False

    print("生成的自定义地图：")
    for row in custom_map:
        print(' '.join(row))

    # 创建环境
    env_train = gym.make("FrozenLake-v1", desc=custom_map, map_name="8x8", is_slippery=False)
    env_test = gym.make("FrozenLake-v1", desc=custom_map, map_name="8x8", is_slippery=False, render_mode="human")

    # 初始化算法
    q_learning = Q_Learning(env_train, env_test)

    # train
    q_learning.train()

    # test
    q_learning.test()

    pygame.quit()