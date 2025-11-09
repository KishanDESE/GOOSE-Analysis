Readme for Rule based detection-
	Rule_based_detection.py -
		Reads the Address, sqNum, stNum, Time since reference or first frame, and attack columns.

		For each address, compares sequential sqNum and stNum values to detect irregularities.

		Marks:

		Red “×” → Detected rule-based anomaly (sqNum not increasing but stNum irregular).

		Black “●” → Ground-truth attack (from labeled data).

		Combines all addresses and attack types into one time-based plot.

		Saves output as: Rule_based_detection.png
