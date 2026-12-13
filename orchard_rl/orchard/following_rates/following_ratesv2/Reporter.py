import math
import random

# from orchard_rl.orchard.actor_critic.policy_network import PolicyNetwork 


class Reporter:
    agent_id: int
    agents: list[int] # list of all agent ids

    budget: float 
    epsilon: float # epsilon <= budget / (number of actors - 1)

    # Following rates: (actor id) -> mu_{i,j}
    # mu_{i,j} = 0 if i = j
    following_rates: dict[int, float]

    # Expected Rewards: actor id -> estimated expected reward that 
    # agent j perceives from agent i's action
    expected_rewards: dict[int, float]

    sum_expected_rewards: dict[int, float]
    n_observations: dict[int, int]

    # Probability of an actor acting
    # Initialized as uniform distribution for round-robin ordering
    acting_probabilities: dict[int, float]

    # Step size for learning expected rewards
    alpha_U: float 

    # Step size for learning following rates
    alpha_mu: float


    def __init__(self, agent_id: int, agents: list[int], budget: float, epsilon: float) -> None:
        self.agent_id = agent_id
        self.agents = agents

        self.budget = budget
        self.epsilon = epsilon

        # Initialize following rates to B / (N-1) for each actor-observer pair
        # Initialize estimated expected rewards to 0
        # Initialize acting probabilites to 1/N (uniform)
        self.following_rates = {}
        self.expected_rewards = {}
        self.acting_probabilities = {}
        self.sum_expected_rewards = {}
        self.n_observations = {}

        for id in agents:
            if id != self.agent_id:
                self.following_rates[id] = (self.budget / (len(self.agents) - 1))
            else:
                self.following_rates[id] = 0
            self.expected_rewards[id] = 0
            self.acting_probabilities[id] = 1/len(self.agents)


            self.sum_expected_rewards[id] = 0
            self.n_observations[id] = 0

        self.alpha_U = 0.1
        self.alpha_mu = 0.01


    def get_reporting_probability(self, actor_id: int) -> float:
        # Return the probabilty of observer reporting to actor
        following_rate = self.following_rates[actor_id]

        return 1 - math.exp(-following_rate) # q(mu_{i,j}) = 1 - exp(-mu_{i,j})

    def _is_reporting(self, actor_id: int) -> bool:
        # Return true if observer is reporting to actor, false if not
        return random.random() < self.get_reporting_probability(actor_id)
    

    def update(self, actor_id: int, perceived_reward: float):
        if actor_id == self.agent_id:
            return

        Uhat_j = self.expected_rewards[actor_id]
        mu_j = self.following_rates[actor_id]

        # update estimated expected rewards
        # Uhat_{i,j} <- Uhat_{i,j} + a_U * (r_i - Uhat_{i,j})
        self.expected_rewards[actor_id] += self.alpha_U * (perceived_reward - Uhat_j)


        # update following rates
        # mu_{i,j} <- mu_{i,j} + a_mu * ( q'(mu_{i,j}) / q(mu_{i,j}) ) * Uhat_{i,j}
        self.following_rates[actor_id] += \
        self.alpha_mu * math.exp(-mu_j) * Uhat_j / (1-math.exp(-mu_j))

        # Project
        to_project = {}
        for id, fr in self.following_rates.items():
            if not id == self.agent_id:
                to_project[id] = fr
        
        to_project = self._project(to_project)

        for id, projected_fr in to_project.items():
            self.following_rates[id] = projected_fr


        # Track empirical expected reward
        self.sum_expected_rewards[actor_id] += perceived_reward
        self.n_observations[actor_id] += 1


    
    def _project(self, fr: dict[int: float]) -> dict[int, float]:
        """
        Project following rates for observer
        """
        eps = self.epsilon
        # shift so the floor is 0, clip below-floor entries
        shifted = {k: max(v - eps, 0.0) for k, v in fr.items()}
        effective_budget = self.budget - len(fr) * eps

        if sum(shifted.values()) <= effective_budget:
            return {k: v + eps for k, v in shifted.items()}

        # Euclidean projection onto the simplex sum = effective_budget
        u = sorted(shifted.values(), reverse=True)
        cssv, theta = 0.0, 0.0
        for i, val in enumerate(u):
            cssv += val
            t = (cssv - effective_budget) / (i + 1)
            if val > t:
                theta = t
            else:
                break

        return {k: max(v - theta, 0.0) + eps for k, v in shifted.items()}

    # Main reporting method
    def get_report(self, actor_id: int, perceived_reward) -> float:
        # If observer is reporting to actor, return the observer's perceived_reward
        # If actor and reporter are the same agent, then return 0
        # Otherwise, return 0
        if actor_id == self.agent_id or self._is_reporting(actor_id):
            return perceived_reward
        # if self._is_reporting(actor_id) and not actor_id == self.agent_id:
        #     self.update(actor_id, perceived_reward)
        #     return perceived_reward
        return 0
    


def solve_for_fr(U: list[float], p: list[float], epsilon: float, budget: float) -> list[float]:
    # Solve for nu via bisection
    small_nu = 1e-100
    large_nu = 100



    # limit for max number of loops
    for _ in range(100):
        mid_nu = (small_nu + large_nu) / 2
        sum = 0
        for j in range(len(U)):
            if U[j] != 0 and p[j] != 0:
                sum += max(epsilon, math.log((p[j]*U[j])/mid_nu)) 
            else:
                sum += epsilon
            
        if budget - 1e-2 <= sum <= budget + 1e-2:
            break
        elif sum > budget:
            small_nu = mid_nu
        elif sum < budget:
            large_nu = mid_nu

    optimal_rates = [max(epsilon, math.log((p[j]*U[j])/mid_nu))
                     if U[j] != 0 and p[j] != 0 else epsilon 
                     for j in range(len(U))] 
    return optimal_rates

def solve_for_all_fr(U, epsilon, budget) -> list[list[float]]:
    p = []
    for i, u in enumerate(U):
        n = len(u)
        p.append([1/n for _ in range(n-1)])
        u.pop(i)
    
    result = []
    for i, u in enumerate(U):
        res = solve_for_fr(u, p[i], epsilon, budget)
        res.insert(i, 0)
        result.append(res)
    return result


