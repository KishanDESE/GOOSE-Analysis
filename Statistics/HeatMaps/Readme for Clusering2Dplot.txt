Readme for Heatmaps generation-
	APPID_MAC_Heatmap.py -
		Cleans one-hot binary columns (APPID + MAC).

		Calculates co-occurrence and normalizes using
		value(x, y) = co-occur(x, y) / max(freq(x), freq(y)).

		Plots and saves a heatmap as APPID_MAC_heatmap.png.
		
	goID_goCBRef_MAC_HeatMap.py - 
		Reads all labeled CSV files (injection, poisoning, masquerade, replay).

		Extracts text features: gocbRef, goID, datSet, and Address.

		Filters only normal (attack == 0) data.

		Builds a co-occurrence matrix showing how often feature values appear together.

		Normalizes using the formula:
		value(x, y) = co-occur(x, y) / max(freq(x), freq(y))

		Plots and saves a yellow-scale heatmap as "heatmap_goID_goCBRef_MAC.png".
