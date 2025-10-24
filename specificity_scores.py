"""
구체성 점수 시스템 구현
- 구체적인 객체명에 높은 점수 부여
- 일반적인 단어들에 낮은 점수 부여
"""

def create_specificity_scores():
    """구체성 점수 딕셔너리 생성"""
    
    # 구체적인 객체명 (높은 점수)
    high_specificity = {
        # 교통수단
        'motorcycle', 'motorbike', 'bicycle', 'bike', 'car', 'truck', 'bus', 'train', 'plane', 'airplane', 'jetliner',
        'moped', 'scooter', 'vehicle',
        
        # 가구/도구
        'utensils', 'spoons', 'forks', 'knives', 'chair', 'table', 'desk', 'bed', 'sofa', 'couch',
        'cabinet', 'shelf', 'drawer', 'lamp', 'mirror', 'clock',
        
        # 음식
        'banana', 'bananas', 'fruit', 'apple', 'orange', 'cake', 'candle', 'candles', 'dessert',
        'food', 'meal', 'bread', 'pizza',
        
        # 동물
        'dog', 'cat', 'bird', 'horse', 'cow', 'sheep', 'pig', 'chicken', 'elephant', 'lion',
        'tiger', 'bear', 'fish', 'shark', 'whale',
        
        # 사람 관련
        'man', 'woman', 'person', 'people', 'child', 'baby', 'boy', 'girl', 'family',
        
        # 건물/장소
        'kitchen', 'bedroom', 'living', 'room', 'office', 'school', 'hospital', 'restaurant',
        'airport', 'station', 'park', 'beach', 'mountain', 'forest',
        
        # 의류
        'shirt', 'pants', 'dress', 'hat', 'helmet', 'shoes', 'boots', 'jacket', 'coat',
        
        # 스포츠/활동
        'ball', 'football', 'soccer', 'basketball', 'tennis', 'golf', 'swimming', 'running',
        'walking', 'riding', 'driving', 'flying',
        
        # 자연
        'tree', 'trees', 'flower', 'flowers', 'grass', 'sky', 'cloud', 'clouds', 'sun',
        'moon', 'star', 'stars', 'water', 'ocean', 'river', 'lake',
        
        # 기타 구체적 객체
        'book', 'books', 'phone', 'computer', 'laptop', 'television', 'tv', 'camera',
        'bag', 'backpack', 'wallet', 'keys', 'watch', 'glasses', 'sunglasses'
    }
    
    # 일반적인 단어들 (낮은 점수)
    low_specificity = {
        # 너무 일반적인 단어들
        'thing', 'things', 'stuff', 'item', 'items', 'object', 'objects', 'place', 'places',
        'area', 'areas', 'space', 'spaces', 'part', 'parts', 'piece', 'pieces',
        
        # 색상 (단독으로는 구체적이지 않음)
        'red', 'blue', 'green', 'yellow', 'white', 'black', 'brown', 'gray', 'grey',
        'orange', 'purple', 'pink',
        
        # 크기/상태 (단독으로는 구체적이지 않음)
        'big', 'small', 'large', 'little', 'huge', 'tiny', 'clean', 'dirty', 'new', 'old',
        'good', 'bad', 'nice', 'beautiful', 'pretty', 'ugly',
        
        # 위치/방향 (단독으로는 구체적이지 않음)
        'front', 'back', 'side', 'top', 'bottom', 'left', 'right', 'center', 'middle',
        'inside', 'outside', 'near', 'far', 'close', 'away',
        
        # 시간 (단독으로는 구체적이지 않음)
        'time', 'day', 'night', 'morning', 'afternoon', 'evening', 'today', 'yesterday',
        'tomorrow', 'now', 'then', 'before', 'after',
        
        # 너무 일반적인 동작
        'doing', 'making', 'having', 'getting', 'going', 'coming', 'looking', 'seeing',
        'being', 'feeling', 'thinking', 'knowing', 'wanting', 'needing',
        
        # 일반적인 장소/시설
        'bathroom', 'toilet', 'sink', 'shower', 'bathtub', 'mirror', 'door', 'window',
        'wall', 'floor', 'ceiling', 'roof', 'ground', 'street', 'road', 'path',
        
        # 일반적인 상황
        'sitting', 'standing', 'lying', 'sleeping', 'eating', 'drinking', 'cooking',
        'working', 'playing', 'reading', 'writing', 'talking', 'listening'
    }
    
    # 점수 매핑
    specificity_scores = {}
    
    # 높은 구체성: 2.0점
    for word in high_specificity:
        specificity_scores[word.lower()] = 2.0
    
    # 낮은 구체성: 0.5점
    for word in low_specificity:
        specificity_scores[word.lower()] = 0.5
    
    # 기본값: 1.0점 (중간 구체성)
    return specificity_scores

def get_specificity_score(word, specificity_scores):
    """단어의 구체성 점수 반환"""
    return specificity_scores.get(word.lower(), 1.0)

# 전역 구체성 점수 딕셔너리
SPECIFICITY_SCORES = create_specificity_scores()

if __name__ == "__main__":
    # 테스트
    test_words = ['motorcycle', 'bathroom', 'toilet', 'utensils', 'clean', 'red', 'person', 'thing']
    
    print("구체성 점수 테스트:")
    for word in test_words:
        score = get_specificity_score(word, SPECIFICITY_SCORES)
        print(f"  {word:12s}: {score:.1f}")
    
    print(f"\n총 {len(SPECIFICITY_SCORES)}개 단어의 구체성 점수 정의됨")
    print(f"높은 구체성 (2.0): {sum(1 for s in SPECIFICITY_SCORES.values() if s == 2.0)}개")
    print(f"낮은 구체성 (0.5): {sum(1 for s in SPECIFICITY_SCORES.values() if s == 0.5)}개")
    print(f"기본값 (1.0): {sum(1 for s in SPECIFICITY_SCORES.values() if s == 0.5)}개")
