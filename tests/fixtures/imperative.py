"""Imperative style code - step by step, mutable state, procedural."""

import sys


def process_file(filename):
    # Open the file
    f = open(filename, "r")
    lines = f.readlines()
    f.close()

    # Process each line
    results = []
    for i in range(len(lines)):
        line = lines[i]
        line = line.strip()
        if len(line) > 0:
            parts = line.split(",")
            if len(parts) >= 2:
                results.append(parts)

    # Sort results
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            if results[i][0] > results[j][0]:
                temp = results[i]
                results[i] = results[j]
                results[j] = temp

    return results


def build_report(data):
    output = ""
    output = output + "REPORT\n"
    output = output + "------\n"
    total = 0
    count = 0
    for item in data:
        val = int(item[1])
        total = total + val
        count = count + 1
        output = output + item[0] + ": " + str(val) + "\n"
    if count > 0:
        avg = total / count
        output = output + "Average: " + str(avg) + "\n"
    return output


def main():
    if len(sys.argv) < 2:
        print("Usage: imperative.py <filename>")
        return
    filename = sys.argv[1]
    results = process_file(filename)
    report = build_report(results)
    print(report)


if __name__ == "__main__":
    main()
