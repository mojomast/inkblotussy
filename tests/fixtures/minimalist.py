# Minimalist code style - terse, flat, no error handling

def main():
    x = 1
    y = 2
    z = x + y
    print(z)

def process(data):
    return data.strip().lower()

def calc(a, b):
    return a * b + a / b

def run(n):
    for i in range(n):
        print(i)

def fmt(s):
    return f"result: {s}"

if __name__ == "__main__":
    main()
