#!/bin/bash

# Boost factor 여러 값으로 테스트

echo "======================================================================"
echo "Boost Factor 테스트 (현재 1.5 vs 2.0 vs 2.5 vs 3.0)"
echo "======================================================================"

# 각 boost factor로 100개 쿼리 테스트
for boost in 1.5 2.0 2.5 3.0; do
    echo ""
    echo "----------------------------------------------------------------------"
    echo "Testing boost_factor = ${boost}"
    echo "----------------------------------------------------------------------"
    
    python3 main.py \
        --use_adaptive \
        --max_queries 100 \
        --dataset mscoco \
        --boost_factor ${boost} \
        2>&1 | tail -n 50
    
    # 로그 파일 이름 변경
    latest_csv=$(ls -t query_logs_*.csv 2>/dev/null | head -1)
    if [ -f "$latest_csv" ]; then
        mv "$latest_csv" "query_logs_boost_${boost}.csv"
        echo "로그 저장: query_logs_boost_${boost}.csv"
    fi
    
    latest_json=$(ls -t query_logs_*.json 2>/dev/null | head -1)
    if [ -f "$latest_json" ]; then
        mv "$latest_json" "query_logs_boost_${boost}.json"
    fi
done

echo ""
echo "======================================================================"
echo "모든 테스트 완료!"
echo "======================================================================"

