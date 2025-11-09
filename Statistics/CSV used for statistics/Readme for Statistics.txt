Readme for Train dataset generation-
CSV used for statistics-
	Divide_CSV_with_attack.py -
		1. Reads each provided train CSVs and cleans column names.
		2. One-hot encodes text columns: Source, Destination, APPID.
		3. Adds string length columns for: gocbRef, goID, datSet.
		4. Converts boolean-like columns to numeric (1=True, 0=False).
		5. Counts occurrences of 'boolean' and 'bit-string' in Data column.
		6. Replaces attack values:
		     0 → Normal
		     1 → Attack label (injection, poisoning, masquerade, replay)
		7. Combines all processed files into one CSV.

		Output:
		- combined_labelled_train.csv
		  (contains numeric, one-hot, boolean, and text-derived features)
		
