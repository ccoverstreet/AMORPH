CONFIG_TEXT = """# Set up everything for an AMORPH run
---

# Number of threads to use
num_threads: 8

# Data file for the run
data_file: "easy_data.txt"

# Which file of DNest4 options to use
dnest4_options_file: "OPTIONS"

# Section for things that affect the inference
inference_assumptions:

    # Control points
    control_points: [10.0, 40.0]

    # Maximum number of peaks
    max_num_narrow_peaks: 10
    max_num_wide_peaks: 10

    # What subset of the domain should the amorphous peaks be allowed to
    # appear in? In these units, the domain goes from 0 to 1.
    left_edge: 0.3
    right_edge: 0.7

"""

OPTIONS_TEXT = """# File containing parameters for DNest4
# Put comments at the top, or at the end of the line.
1	# Number of particles
20000	# new level interval
50000	# save interval
100	# threadSteps - how many steps each thread should do independently before communication
0	# maximum number of levels
10	# Backtracking scale length (lambda in the paper)
100	# Strength of effect to force histogram to equal push. 0-10 is best. (beta in the paper)
10000	# Maximum number of saves (0 = infinite)
"""

def init_project_main():
    print("HELLO")
    with open("./OPTIONS", "w") as f:
        f.write(OPTIONS_TEXT)

    with open("./config.yaml", "w") as f:
        f.write(CONFIG_TEXT)




if __name__ == "__main__":
    init_project_main()
