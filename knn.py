def euclidean_distance(point1, point2):
    dx = point1[0] - point2[0]
    dy = point1[1] - point2[1]
    return (dx**2 + dy**2) ** 0.5


def get_neighbors(Xs, ys, new_point, k):
    distances = []
    
    for i in range(len(Xs)):
        d = euclidean_distance(Xs[i], new_point)
        distances.append((Xs[i], ys[i], d))
    
    distances.sort(key=lambda x: x[2])
    
    return distances[:k]


def majority_vote(neighbors):
    counts = {}
    
    for point, label, dist in neighbors:
        if label in counts:
            counts[label] += 1
        else:
            counts[label] = 1
    
    best_label = None
    best_count = 0
    
    for label, count in counts.items():
        if count > best_count:
            best_count = count
            best_label = label
    
    return best_label


def knn_predict(Xs, ys, new_point, k=3):
    neighbors = get_neighbors(Xs, ys, new_point, k)
    prediction = majority_vote(neighbors)
    return prediction


# 1. Дані
Xs = [
    [9, 1], [8, 2], [9, 2], [7, 3],
    [4, 8], [3, 9], [5, 7], [4, 9],
    [6, 5], [5, 4], [6, 4], [5, 6]
]
ys = [
    "espresso", "espresso", "espresso", "espresso",
    "sweet_latte", "sweet_latte", "sweet_latte", "sweet_latte",
    "cappuccino", "cappuccino", "cappuccino", "cappuccino"
]

# 2. Функції 
def euclidean_distance(point1, point2):
    dx = point1[0] - point2[0]
    dy = point1[1] - point2[1]
    return (dx**2 + dy**2) ** 0.5

def get_neighbors(Xs, ys, new_point, k):
    distances = []
    for i in range(len(Xs)):
        d = euclidean_distance(Xs[i], new_point)
        distances.append((Xs[i], ys[i], d))
    distances.sort(key=lambda x: x[2])
    return distances[:k]

def majority_vote(neighbors):
    counts = {}
    for point, label, dist in neighbors:
        counts[label] = counts.get(label, 0) + 1
    return max(counts, key=counts.get)

def knn_predict(Xs, ys, new_point, k=3):
    neighbors = get_neighbors(Xs, ys, new_point, k)
    return majority_vote(neighbors)

# 3. Тестування
test_points = [
    ([8, 1], "очікувано близько до espresso"),
    ([4, 8], "очікувано близько до sweet_latte"),
    ([6, 5], "очікувано близько до cappuccino"),
    ([7, 4], "цікава прикордонна точка"),  
]

for point, expected in test_points:
    neighbors = get_neighbors(Xs, ys, point, k=3)
    prediction = majority_vote(neighbors)
    
    print(f"Точка {point}")
    print(f"Очікується: {expected}")
    print(f"Прогноз: {prediction}")
    print(f"Сусіди:")
    for p, label, d in neighbors:
        print(f"{p} → {label} (d={d:.2f})")
    print()