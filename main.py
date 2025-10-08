# FINALIZED CODE - VERSION 3 - 18 aug 2025

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from collections import deque
import random
from tabulate import tabulate
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse import csr_matrix
import networkx as nx

# Setting up environment seeds for consistent and reproducible results
np.random.seed(42)
tf.random.set_seed(42)

class WRSNEnv:
    """
    The environment for the Wireless Rechargeable Sensor Network (WRSN) simulation.
    This class handles the state of the network, including sensor energy levels,
    MC position and energy, and data transmission dynamics.
    """
    def __init__(self, num_sensors=15, max_lifetime=100.0):
        self.num_sensors = num_sensors
        self.depot_position = np.array([0, 0])  # Depot for MC battery replacement
        self.bs_position = np.array([5, 5])      # Base Station for data collection
        self.max_lifetime = max_lifetime         # Termination condition for the simulation

        # --- Data Collection Parameters (energy costs per unit of data) ---
        self.data_energy_generate = 0.05
        self.data_energy_transmit = 0.03

        # Generate sensor positions and establish the MST for data routing
        # The MST acts as the fixed multi-hop data path to the Base Station.
        self.sensor_positions, self.mst_tree = self._create_mst_network()

        # Define the state and action spaces for the DRL agent
        # State: sensor energy (N), consumption rates (N), failed sensors (N),
        #        MC energy (1), MC position (2), mu vector (N+1)
        self.state_size = num_sensors * 3 + 3 + (num_sensors + 1)
        self.action_size_discrete = num_sensors + 1  # Discrete action for selecting a target (0=depot, 1-N=sensors)

        # Define other parameters from the research paper
        self.mc_energy_max = 10.0
        self.mc_energy_min = 0.5
        self.mc_moving_speed = 1.0  # meters per second
        self.mc_energy_rate_moving = 0.1  # Joules per meter
        self.mc_charging_rate = 0.5  # Joules per second
        self.sensor_energy_max = 1.0

        self.reset()

    def _create_mst_network(self):
        """
        Generates random sensor positions and computes a Minimum Spanning Tree (MST)
        to define the data routing paths to the Base Station.
        """
        # Randomly place sensors in a 10x10 grid
        sensor_positions = np.random.uniform(0, 10, (self.num_sensors, 2))

        # Combine all nodes (BS and sensors) for MST calculation
        all_nodes_positions = np.vstack([self.bs_position, sensor_positions])
        num_nodes = self.num_sensors + 1

        # Calculate the pairwise distance matrix for all nodes
        dist_matrix = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                dist = np.linalg.norm(all_nodes_positions[i] - all_nodes_positions[j])
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist

        # Compute the MST using Kruskal's algorithm (via scipy's function)
        T = minimum_spanning_tree(csr_matrix(dist_matrix))

        # Convert the sparse matrix into a NetworkX graph for easier traversal
        G = nx.from_scipy_sparse_array(T, create_using=nx.DiGraph)

        # Orient the edges of the MST to point towards the Base Station (node 0)
        for i in range(1, num_nodes):
            try:
                # Find the shortest path to the BS
                path = nx.shortest_path(G, source=i, target=0)
                # Re-orient edges along this path
                for j in range(len(path) - 1):
                    source, target = path[j], path[j+1]
                    # If a reverse edge exists, remove it and re-add to ensure directionality
                    if G.has_edge(target, source):
                        G.remove_edge(target, source)
                    G.add_edge(source, target)
            except nx.NetworkXNoPath:
                # If a sensor is isolated, connect it directly to the BS
                G.add_edge(i, 0)

        return sensor_positions, G

    def _compute_data_transmission_energy(self):
        """
        Simulates data transmission for a single time step and calculates
        the energy consumption for all sensors based on the MST.
        """
        energy_consumed = np.zeros(self.num_sensors)
        packets_transmitted = np.zeros(self.num_sensors)

        # Get a list of all sensors (nodes 1 to N in the MST graph)
        sensors = list(range(1, self.num_sensors + 1))

        # Use topological sort to process nodes from leaves to the root (BS)
        try:
            sorted_nodes = list(nx.topological_sort(self.mst_tree))
        except nx.NetworkXUnfeasible:
            # Fallback if the graph isn't a perfect DAG, sort by distance from BS
            sorted_nodes = sorted(sensors, key=lambda i: nx.shortest_path_length(self.mst_tree, source=i, target=0))

        # Process nodes in reverse order to simulate data aggregation from leaves to root
        for i in reversed(sorted_nodes):
            if i == 0: continue  # Skip the Base Station itself

            # A sensor's own data packet
            num_packets = 1
            # Add packets from its children nodes in the MST (predecessors in the directed graph)
            children = [node for node in self.mst_tree.predecessors(i)]
            for child in children:
                # The total number of packets a child forwards is its own packet plus all
                # packets from its descendants.
                num_packets += len(nx.descendants(self.mst_tree, child)) + 1

            # Calculate energy cost: generation + transmission of all aggregated packets
            energy_consumed[i-1] = self.data_energy_generate + (self.data_energy_transmit * num_packets)
            packets_transmitted[i-1] = num_packets

        return energy_consumed, packets_transmitted

    def reset(self):
        """Resets the environment to its initial state for a new episode."""
        # Initial sensor energy is randomized within a higher range for better simulation stability
        self.sensors_energy = np.random.uniform(20.0, 30.0, self.num_sensors)
        self.consumption_rates = np.random.uniform(0.01, 0.05, self.num_sensors)
        self.failed_sensors = np.zeros(self.num_sensors, dtype=int)
        self.mc_energy = self.mc_energy_max
        self.mc_position = self.depot_position.copy()
        self.total_time = 0.0
        # The 'mu' vector tracks which node is the current charging target
        self.mu = np.zeros(self.num_sensors + 1)
        self.mu[0] = 1  # Initial position is at the depot
        return self.get_state()

    def get_state(self):
        """Compiles all relevant environment information into a single state vector."""
        return np.concatenate([
            self.sensors_energy,
            self.consumption_rates,
            self.failed_sensors,
            np.array([self.mc_energy]),
            self.mc_position.flatten(),
            self.mu
        ])

    def step(self, action_discrete, action_continuous):
        """
        Executes a single step in the environment based on the agent's actions.
        Updates the state and calculates the reward.
        """
        # Validate the discrete action to ensure it's a valid target
        if not (0 <= action_discrete <= self.num_sensors):
            raise ValueError(f"Invalid action_discrete: {action_discrete}, must be 0 to {self.num_sensors}")

        # Update the mu vector to reflect the new target (Constraint C6 from the paper)
        self.mu = np.zeros(self.num_sensors + 1)
        self.mu[action_discrete] = 1

        target = action_discrete
        # Clip continuous action to a valid charging time (0 to 1 second)
        charge_time = np.clip(action_continuous[0], 0, 1.0)

        # Determine the target position (depot or a sensor)
        target_pos = self.depot_position if target == 0 else self.sensor_positions[target - 1]
        distance = np.linalg.norm(self.mc_position - target_pos)

        # Calculate time and energy costs for the current step
        move_time = distance / self.mc_moving_speed
        move_energy_cost = self.mc_energy_rate_moving * distance
        charge_energy_cost = self.mc_charging_rate * charge_time if target != 0 else 0
        total_energy_cost = move_energy_cost + charge_energy_cost

        # Update the MC's state and enforce energy constraints (C4, C5)
        self.mc_position = target_pos.copy()
        if self.mc_energy - total_energy_cost >= self.mc_energy_min:
            self.mc_energy -= total_energy_cost
            if target != 0:
                # Update the targeted sensor's energy from charging
                self.sensors_energy[target - 1] = min(self.sensor_energy_max, self.sensors_energy[target - 1] + self.mc_charging_rate * charge_time)
        else:
            # If the MC can't make the trip, a simplified model for returning to depot
            self.mc_energy = self.mc_energy_max
            self.mc_position = self.depot_position.copy()

        # Update network state with consumption over the time step (C3)
        time_step = move_time + charge_time
        self.total_time += time_step

        self.sensors_energy -= self.consumption_rates * time_step
        # Apply energy cost from data transmission
        data_energy_consumption, packets_transmitted_by_node = self._compute_data_transmission_energy()
        self.sensors_energy -= data_energy_consumption

        # Enforce sensor energy bounds (C2) and update failed sensors
        self.sensors_energy = np.clip(self.sensors_energy, 0, self.sensor_energy_max)
        self.failed_sensors = (self.sensors_energy <= 0).astype(int)

        # --- Compute Reward and Termination Condition ---
        # Simplified reward function (based on paper's concepts)
        reward = time_step - np.sum(self.failed_sensors) * 10

        # Termination conditions based on problem formulation (C7, C8)
        max_failed_sensors = 0.5 * self.num_sensors
        num_failed_sensors = np.sum(self.failed_sensors)

        done = False
        termination_reason = None
        if num_failed_sensors >= max_failed_sensors:
            done = True
            termination_reason = f"Too many sensors failed ({num_failed_sensors}/{self.num_sensors})"
        elif self.total_time >= self.max_lifetime:
            done = True
            termination_reason = f"Total time exceeded max_lifetime ({self.total_time:.2f}/{self.max_lifetime})"

        # Prepare and print step information
        alive_nodes = self.num_sensors - num_failed_sensors
        table = [
            ["Target Node", target],
            ["Charging Time", f"{charge_time:.2f}"],
            ["Sensor Charges", [f"{charge:.2f}" for charge in self.sensors_energy]],
            ["MC Energy", f"{self.mc_energy:.2f}"],
            ["Move Time", f"{move_time:.2f}"],
            ["Alive Nodes", alive_nodes],
            ["Dead Nodes", num_failed_sensors]
        ]
        print("\nStep Info:")
        print(tabulate(table, tablefmt="grid"))

        return self.get_state(), reward, done, {"termination_reason": termination_reason, "packets_transmitted_by_node": packets_transmitted_by_node, "data_energy_consumed": data_energy_consumption}

# --- DRL Agent Classes (DQN and DDPG) ---
# These classes implement the deep reinforcement learning models as described
# in the research paper to handle the hybrid action space.

class DQN:
    """Implements a Deep Q-Network for discrete action selection (charging target)."""
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.model = self.build_model()
        self.target_model = self.build_model()
        self.update_target_model()

    def build_model(self):
        # A simple MLP with two hidden layers
        inputs = layers.Input(shape=(self.state_size,))
        x = layers.Dense(64, activation='relu')(inputs)
        x = layers.Dense(64, activation='relu')(x)
        outputs = layers.Dense(self.action_size, activation='linear')(x)
        model = Model(inputs, outputs)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
        return model

    def update_target_model(self):
        # Update target network weights from the main network
        self.target_model.set_weights(self.model.get_weights())

    def act(self, state):
        # Epsilon-greedy action selection for exploration
        if np.random.rand() <= self.epsilon:
            return np.random.choice(self.action_size)
        state = tf.convert_to_tensor(state[None, :], dtype=tf.float32)
        q_values = self.model(state, training=False)
        return np.argmax(q_values[0])

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    @tf.function(reduce_retracing=True)
    def train_step(self, states, actions, rewards, next_states, dones):
        # Calculate target Q-values for training
        targets = self.model(states, training=False)
        next_q_values = self.target_model(next_states, training=False)
        max_next_q = tf.reduce_max(next_q_values, axis=1)
        updates = rewards + self.gamma * max_next_q * (1.0 - dones)
        indices = tf.expand_dims(actions, 1)
        targets = tf.tensor_scatter_nd_update(targets, indices, updates)
        self.model.train_on_batch(states, targets)

    def train(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*minibatch)
        states = tf.convert_to_tensor(states, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.int32)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        next_states = tf.convert_to_tensor(next_states, dtype=tf.float32)
        dones = tf.convert_to_tensor([float(d) for d in dones], dtype=tf.float32)
        self.train_step(states, actions, rewards, next_states, dones)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

class DDPG:
    """Implements a Deep Deterministic Policy Gradient agent for continuous action (charging time)."""
    def __init__(self, state_size):
        self.state_size = state_size
        self.action_size = 1
        self.memory = deque(maxlen=2000)
        self.gamma = 0.99
        self.tau = 0.005  # Soft update parameter for target networks
        self.actor = self.build_actor()
        self.critic = self.build_critic()
        self.target_actor = self.build_actor()
        self.target_critic = self.build_critic()
        self.update_target_networks(tau=1.0)  # Initial hard update
        self.noise = np.random.normal(0, 0.1)

    def build_actor(self):
        # Actor network to map state to continuous action
        inputs = layers.Input(shape=(self.state_size,))
        x = layers.Dense(64, activation='relu')(inputs)
        x = layers.Dense(64, activation='relu')(x)
        outputs = layers.Dense(self.action_size, activation='tanh')(x)
        outputs = 0.5 * (outputs + 1)  # Scale output from [-1, 1] to [0, 1]
        model = Model(inputs, outputs)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), loss='mse')
        return model

    def build_critic(self):
        # Critic network to evaluate the action-value function Q(s,a)
        state_input = layers.Input(shape=(self.state_size,))
        action_input = layers.Input(shape=(self.action_size,))
        x = layers.Concatenate()([state_input, action_input])
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dense(64, activation='relu')(x)
        outputs = layers.Dense(1, activation='linear')(x)
        model = Model([state_input, action_input], outputs)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
        return model

    def update_target_networks(self, tau):
        # Soft update for target network weights
        for target, source in [(self.target_actor, self.actor), (self.target_critic, self.critic)]:
            target_weights = target.get_weights()
            source_weights = source.get_weights()
            for i in range(len(target_weights)):
                target_weights[i] = tau * source_weights[i] + (1 - tau) * target_weights[i]
            target.set_weights(target_weights)

    def act(self, state):
        # Get action from the actor network and add noise for exploration
        state = tf.convert_to_tensor(state[None, :], dtype=tf.float32)
        action = self.actor(state, training=False)[0]
        return action + self.noise

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    @tf.function(reduce_retracing=True)
    def train_step(self, states, actions, rewards, next_states, dones):
        # Train the critic and actor networks
        next_actions = self.target_actor(next_states, training=False)
        target_q_values = self.target_critic([next_states, next_actions], training=False)
        targets = rewards[:, None] + self.gamma * target_q_values * (1.0 - dones[:, None])
        self.critic.train_on_batch([states, actions], targets)

        with tf.GradientTape() as tape:
            pred_actions = self.actor(states, training=True)
            critic_values = self.critic([states, pred_actions], training=False)
            actor_loss = -tf.reduce_mean(critic_values)
        actor_grads = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor.optimizer.apply_gradients(zip(actor_grads, self.actor.trainable_variables))

    def train(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*minibatch)
        states = tf.convert_to_tensor(states, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.float32)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        next_states = tf.convert_to_tensor(next_states, dtype=tf.float32)
        dones = tf.convert_to_tensor([float(d) for d in dones], dtype=tf.float32)
        self.train_step(states, actions, rewards, next_states, dones)
        self.update_target_networks(self.tau)

# --- Main training and visualization loop ---
if __name__ == "__main__":
    # Initialize the environment and DRL agents
    env = WRSNEnv(num_sensors=15)
    dqn = DQN(env.state_size, env.action_size_discrete)
    ddpg = DDPG(env.state_size)

    # Data collection lists for later plotting
    sensor_energies = []
    mc_positions = []
    alive_nodes = []
    dead_nodes = []
    steps = []
    total_packets_transmitted = []
    total_data_energy_consumed = []
    node_packets = [[] for _ in range(env.num_sensors)]
    node_energy_consumed = [[] for _ in range(env.num_sensors)]

    state = env.reset()
    total_reward = 0
    step = 0
    episodes = 10
    simulation_terminated = False
    max_visualization_steps = 20

    # Main training loop iterating through a number of episodes
    for e in range(episodes):
        if simulation_terminated:
            break
        episode_reward = 0
        episode_steps = 0
        done = False
        while not done:
            step += 1
            episode_steps += 1

            # Stop the loop early to get clean data for initial visualization
            if step > max_visualization_steps:
                done = True

            # Agent selects a discrete action (target) and a continuous action (charge time)
            action_discrete = dqn.act(state)
            action_continuous = ddpg.act(state)

            # Take a step in the environment
            next_state, reward, done, info = env.step(action_discrete, action_continuous)
            print(f"Episode {e+1}, Step {episode_steps}, Reward: {reward:.2f}")

            # Collect data for visualizations
            sensor_energies.append(env.sensors_energy.copy())
            mc_positions.append(env.mc_position.copy())
            alive_nodes.append(env.num_sensors - np.sum(env.failed_sensors))
            dead_nodes.append(np.sum(env.failed_sensors))
            steps.append(step)

            # Store total data transmission stats
            total_packets_transmitted.append(np.sum(info["packets_transmitted_by_node"]))
            total_data_energy_consumed.append(np.sum(info["data_energy_consumed"]))

            # Store node-specific data
            for i in range(env.num_sensors):
                node_packets[i].append(info["packets_transmitted_by_node"][i])
                node_energy_consumed[i].append(info["data_energy_consumed"][i])

            # Store the experience in the replay buffers
            dqn.remember(state, action_discrete, reward, next_state, done)
            ddpg.remember(state, action_continuous, reward, next_state, done)
            state = next_state
            total_reward += reward
            episode_reward += reward

            if done:
                if info["termination_reason"]:
                    print(f"Simulation Terminated: {info['termination_reason']}")
                    simulation_terminated = True
                break

        if not simulation_terminated:
            # Train the agents from the replay buffers
            dqn.train()
            ddpg.train()
            # Update target networks
            dqn.update_target_model()
            ddpg.update_target_networks(ddpg.tau)
            print(f"Episode {e+1}/{episodes}, Episode Reward: {episode_reward:.2f}, Total Reward: {total_reward:.2f}, Epsilon: {dqn.epsilon:.2f}")

    # --- Plotting and Visualization Section ---
    # Visualization 1: Sensor Energy Levels Over Time
    plt.figure(figsize=(12, 6))
    sensor_energies = np.array(sensor_energies)
    for i in range(env.num_sensors):
        plt.plot(steps, sensor_energies[:, i], label=f'Sensor {i+1}')
    plt.xlabel('Step')
    plt.ylabel('Energy Level')
    plt.title('Sensor Energy Levels Over Time')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Visualization 2: MC Movement and Network Topology
    plt.figure(figsize=(10, 10))
    mc_positions = np.array(mc_positions)

    pos_map = {0: env.bs_position}
    for i, pos in enumerate(env.sensor_positions):
        pos_map[i+1] = pos
    nx.draw_networkx_edges(env.mst_tree, pos=pos_map, edge_color='gray', style='dashed', alpha=0.6)

    plt.scatter(env.sensor_positions[:, 0], env.sensor_positions[:, 1], c='blue', s=100, label='Sensors', zorder=5)
    plt.scatter(env.bs_position[0], env.bs_position[1], c='red', s=200, marker='s', label='Base Station', zorder=5)
    plt.scatter(env.depot_position[0], env.depot_position[1], c='purple', s=200, marker='D', label='Depot', zorder=5)

    plt.plot(mc_positions[:, 0], mc_positions[:, 1], 'g--', linewidth=2, label='MC Trajectory', zorder=4)
    plt.scatter(mc_positions[-1, 0], mc_positions[-1, 1], c='green', s=150, marker='*', label='MC Final Position', zorder=6)

    for i, (x, y) in enumerate(env.sensor_positions):
        plt.text(x, y, f'S{i+1}', ha='center', va='bottom')
    plt.text(env.bs_position[0], env.bs_position[1], 'BS', ha='center', va='bottom')
    plt.text(env.depot_position[0], env.depot_position[1], 'Dpt', ha='center', va='bottom')

    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Mobile Charger Movement and Data Aggregation Topology')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Visualization 3: Alive/Dead Nodes Over Time
    plt.figure(figsize=(12, 6))
    plt.stackplot(steps, alive_nodes, dead_nodes, labels=['Alive Nodes', 'Dead Nodes'], colors=['#66BB6A', '#EF5350'])
    plt.xlabel('Step')
    plt.ylabel('Number of Nodes')
    plt.title('Alive and Dead Nodes Over Time')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.show()

    # Visualization 4: Total Packets and Energy
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.bar(steps, total_packets_transmitted, color='skyblue')
    plt.xlabel('Step')
    plt.ylabel('Total Packets Transmitted')
    plt.title('Total Packets Transmitted Per Step')
    plt.grid(axis='y', linestyle='--')

    plt.subplot(1, 2, 2)
    plt.bar(steps, total_data_energy_consumed, color='salmon')
    plt.xlabel('Step')
    plt.ylabel('Total Energy Consumed (J)')
    plt.title('Total Data Transmission Energy Consumed Per Step')
    plt.grid(axis='y', linestyle='--')

    plt.tight_layout()
    plt.show()

    # Visualization 5: Node-Specific Workload Analysis - Improved Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    colors = sns.color_palette("husl", env.num_sensors)

    # Plotting Energy Consumption per Node
    x_positions = np.arange(len(steps))
    for i in range(env.num_sensors):
        ax1.bar(x_positions + i * 0.05, node_energy_consumed[i], width=0.05, label=f'S{i+1}', color=colors[i])
    ax1.set_xlabel('Step', fontsize=12)
    ax1.set_ylabel('Energy Consumed (J)', fontsize=12)
    ax1.set_title('Data Transmission Energy Consumed Per Node', fontsize=14)
    ax1.set_xticks(x_positions + (env.num_sensors - 1) * 0.05 / 2)
    ax1.set_xticklabels(steps)
    ax1.grid(axis='y', linestyle='--')
    ax1.legend(title='Sensor ID', bbox_to_anchor=(1.05, 1), loc='upper left')

    # Plotting Packets Handled per Node
    for i in range(env.num_sensors):
        ax2.bar(x_positions + i * 0.05, node_packets[i], width=0.05, label=f'S{i+1}', color=colors[i])
    ax2.set_xlabel('Step', fontsize=12)
    ax2.set_ylabel('Packets Handled', fontsize=12)
    ax2.set_title('Packets Handled Per Node', fontsize=14)
    ax2.set_xticks(x_positions + (env.num_sensors - 1) * 0.05 / 2)
    ax2.set_xticklabels(steps)
    ax2.grid(axis='y', linestyle='--')
    ax2.legend(title='Sensor ID', bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.show()