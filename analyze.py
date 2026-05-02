import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from parse_logs import NginxLogParser


class LogAnalyzer:
    def __init__(self, logs: List[Dict] = None):
        self.df = self._convert_to_dataframe(logs) if logs else None

    def _convert_to_dataframe(self, logs: List[Dict]) -> pd.DataFrame:
        if not logs:
            return pd.DataFrame()
        
        df = pd.DataFrame(logs)
        if 'time_local' in df.columns:
            df['time_local'] = pd.to_datetime(df['time_local'])
        return df

    def load_from_json(self, json_file: str):
        self.df = pd.read_json(json_file)
        if 'time_local' in self.df.columns:
            self.df['time_local'] = pd.to_datetime(self.df['time_local'])
        return self

    def load_from_log_file(self, log_file: str):
        parser = NginxLogParser(log_file)
        logs = parser.parse_all()
        self.df = self._convert_to_dataframe(logs)
        return self

    def filter_by_date_range(self, start_date: datetime, end_date: datetime) -> 'LogAnalyzer':
        if self.df is None or 'time_local' not in self.df.columns:
            return self
        
        filtered_df = self.df[
            (self.df['time_local'] >= start_date) & 
            (self.df['time_local'] <= end_date)
        ]
        new_analyzer = LogAnalyzer()
        new_analyzer.df = filtered_df
        return new_analyzer

    def calculate_error_rate(self) -> Dict[str, float]:
        if self.df is None or self.df.empty:
            return {
                'total_requests': 0,
                'error_requests': 0,
                'error_rate': 0.0,
                'client_error_rate': 0.0,
                'server_error_rate': 0.0
            }

        total = len(self.df)
        client_errors = len(self.df[(self.df['status'] >= 400) & (self.df['status'] < 500)])
        server_errors = len(self.df[(self.df['status'] >= 500) & (self.df['status'] < 600)])
        total_errors = client_errors + server_errors

        return {
            'total_requests': total,
            'error_requests': total_errors,
            'error_rate': total_errors / total if total > 0 else 0.0,
            'client_error_rate': client_errors / total if total > 0 else 0.0,
            'server_error_rate': server_errors / total if total > 0 else 0.0,
            'client_errors': client_errors,
            'server_errors': server_errors
        }

    def calculate_latency_percentiles(self, percentiles: List[float] = None) -> Dict[str, float]:
        if self.df is None or self.df.empty:
            return {}

        if percentiles is None:
            percentiles = [0.5, 0.75, 0.9, 0.95, 0.99, 0.999]

        if 'request_time' not in self.df.columns:
            return {}

        result = {}
        for p in percentiles:
            percentile_value = self.df['request_time'].quantile(p)
            key = self._format_percentile_key(p)
            result[key] = percentile_value

        result['avg'] = self.df['request_time'].mean()
        result['min'] = self.df['request_time'].min()
        result['max'] = self.df['request_time'].max()
        result['count'] = len(self.df)

        return result

    def _format_percentile_key(self, percentile: float) -> str:
        pct = percentile * 100
        if pct.is_integer():
            return f"P{int(pct)}"
        else:
            key = f"P{pct}"
            key = key.rstrip('0').rstrip('.') if '.' in key else key
            return key

    def get_status_distribution(self) -> Dict[int, int]:
        if self.df is None or self.df.empty:
            return {}
        
        status_counts = self.df['status'].value_counts().to_dict()
        return dict(sorted(status_counts.items()))

    def get_hourly_trends(self) -> pd.DataFrame:
        if self.df is None or self.df.empty or 'time_local' not in self.df.columns:
            return pd.DataFrame()

        df = self.df.copy()
        df['hour'] = df['time_local'].dt.hour
        df['is_error'] = (df['status'] >= 400)

        hourly_stats = df.groupby('hour').agg({
            'status': 'count',
            'is_error': 'sum',
            'request_time': ['mean', lambda x: x.quantile(0.99)]
        }).reset_index()

        hourly_stats.columns = ['hour', 'requests', 'errors', 'avg_response_time', 'p99_response_time']
        hourly_stats['error_rate'] = hourly_stats['errors'] / hourly_stats['requests']

        return hourly_stats

    def get_daily_report(self) -> Dict[str, Any]:
        if self.df is None or self.df.empty:
            return {}

        error_stats = self.calculate_error_rate()
        latency_stats = self.calculate_latency_percentiles()
        status_dist = self.get_status_distribution()
        hourly_trends = self.get_hourly_trends()

        report = {
            'summary': {
                'report_time': datetime.now().isoformat(),
                'data_start': self.df['time_local'].min().isoformat() if 'time_local' in self.df.columns and not self.df.empty else None,
                'data_end': self.df['time_local'].max().isoformat() if 'time_local' in self.df.columns and not self.df.empty else None,
            },
            'error_statistics': error_stats,
            'latency_statistics': latency_stats,
            'status_distribution': status_dist,
            'hourly_trends': hourly_trends.to_dict(orient='records')
        }

        return report


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description='分析 Nginx 日志数据')
    parser.add_argument('-f', '--file', required=True, help='日志文件路径（原始日志或 JSON）')
    parser.add_argument('-j', '--json', action='store_true', help='输入文件是 JSON 格式')
    parser.add_argument('-o', '--output', help='输出分析结果到 JSON 文件')
    parser.add_argument('-p', '--percentiles', nargs='+', type=float, default=[0.5, 0.75, 0.9, 0.95, 0.99],
                        help='计算延迟百分位数，默认: 0.5 0.75 0.9 0.95 0.99')

    args = parser.parse_args()

    analyzer = LogAnalyzer()
    
    if args.json:
        analyzer.load_from_json(args.file)
    else:
        analyzer.load_from_log_file(args.file)

    print("=" * 60)
    print("Nginx 日志分析报告")
    print("=" * 60)

    error_stats = analyzer.calculate_error_rate()
    print("\n【错误统计】")
    print(f"  总请求数: {error_stats['total_requests']}")
    print(f"  错误请求数: {error_stats['error_requests']}")
    print(f"  错误率: {error_stats['error_rate']:.2%}")
    print(f"  客户端错误率 (4xx): {error_stats['client_error_rate']:.2%}")
    print(f"  服务器错误率 (5xx): {error_stats['server_error_rate']:.2%}")

    latency_stats = analyzer.calculate_latency_percentiles(args.percentiles)
    print("\n【延迟统计 (秒)】")
    for key, value in latency_stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    status_dist = analyzer.get_status_distribution()
    print("\n【状态码分布】")
    for status, count in status_dist.items():
        print(f"  {status}: {count}")

    hourly_trends = analyzer.get_hourly_trends()
    if not hourly_trends.empty:
        print("\n【每小时趋势】")
        print("  小时  请求数  错误数  错误率  平均响应时间  P99响应时间")
        print("  " + "-" * 65)
        for _, row in hourly_trends.iterrows():
            print(f"  {row['hour']:02d}:00 {row['requests']:>6} {row['errors']:>6} {row['error_rate']:>6.1%} "
                  f"{row['avg_response_time']:>10.4f}s {row['p99_response_time']:>10.4f}s")

    if args.output:
        report = analyzer.get_daily_report()
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n分析报告已保存到: {args.output}")


if __name__ == "__main__":
    main()
