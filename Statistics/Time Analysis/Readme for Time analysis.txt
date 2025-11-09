Readme for Rule based detection-
	IQR_plot_delta_t.py -
		Reads four CSVs: injection, poisoning, masquerade, replay

		Computes Δt = difference between consecutive timestamps

		Splits data by "attack" column (0 = normal, 1 = attack)

		Plots boxplots showing IQR distributions with summary stats (Mean, Median, Q3, etc.)
	
	TimePlot.py
		Reads four labeled CSVs: injection, poisoning, masquerade, replay

		Sorts data by "Time since reference or first frame"

		Plots "attack" column (0 = normal, 1 = attack) over time for each dataset (different attacks)

		Creates a 2×2 subplot grid, one per attack type
