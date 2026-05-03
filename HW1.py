import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Exercise A
def bystander_model(N, Altruism):  
    # probability of at least one rescue
    rescue = 1 - ((1 - Altruism) ** N)
    
    return rescue

# Testing
N = 20  
Altruism = 0.4
probability = bystander_model(N, Altruism)
print(f"Probability of rescue with {N} bystanders and altruism level {Altruism}: {probability:.4f}")

N2 = 3  
Altruism2 = 0.7
probability = bystander_model(N2, Altruism2)
print(f"Probability of rescue with {N2} bystanders and altruism level {Altruism2}: {probability:.4f}")

N3 = 3  
Altruism2 = 0.92
probability = bystander_model(N2, Altruism2)
print(f"Probability of rescue with {N2} bystanders and altruism level {Altruism2}: {probability:.4f}")

# Exercise B
# See jackie_coughlin_supporting_data.csv

# Exercise C
# See jackie_coughlin_falsifying_data.csv

# Exercise D
def minus_log_likelihood(filename, A):
    # Read the data from the CSV file
    df = pd.read_csv(filename)
    
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # Initialize MLL
    MLL = 0.0
    
    # Calculate the MLL
    for index, row in df.iterrows():
        N = row['number_of_bystanders']
        saved = row['saved']
        
        # Using bystander_model function to compute the likelihood 
        p = bystander_model(N, A)
        # If the person was saved, we use the probability, otherwise we use (1 - probability)
        p_data = p if saved == 1 else (1 - p)
        
        # Calculate the log likelihood and update MLL as long as p_data is nonzero
        if p_data > 0: 
            # Based off the MLL calculation given in spec
            MLL -= np.log(p_data)
    
    return MLL

# Define the altruism level A using my best guess
A = 0.83 

# Compute MLL and print results
supporting_MLL = minus_log_likelihood('/h/jcough05/CS134/jackie_coughlin_supporting_data.csv', A)
falsifying_MLL = minus_log_likelihood('/h/jcough05/CS134/jackie_coughlin_falsifying_data.csv', A)
empirical_MLL = minus_log_likelihood('/h/jcough05/CS134/empirical.csv', A)
print("Supporting MLL:", supporting_MLL)
print("Falsifying MLL:", falsifying_MLL)
print("Empirical MLL:", empirical_MLL)

# Exercise E
# Generate A values from 0 to 1
A_values = np.linspace(0, 1, 100)
mll_values = []

# Compute MLL for each A value
for A in A_values:
    mll = minus_log_likelihood('/h/jcough05/CS134/empirical.csv', A)
    mll_values.append(mll)

# Plotting the results
plt.figure(figsize=(10, 6))
plt.plot(A_values, mll_values, marker='o')
plt.title('MLL vs. A')
plt.xlabel('A')
plt.ylabel('MLL')
plt.grid()
plt.xlim(0, 1)
plt.ylim(min(mll_values), max(mll_values))
plt.axhline(y=min(mll_values), color='r', linestyle='--', label='Minimum MLL')
plt.legend()
plt.savefig('mll_vs_altruism.png') 
plt.show()
