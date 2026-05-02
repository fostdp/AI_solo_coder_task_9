import re
import os
import logging
from datetime import datetime
from typing import List, Dict, Optional, Iterator, Tuple
from dataclasses import dataclass


logger = logging.getLogger(__name__)

MAX_LINE_LENGTH = 16384
MAX_URI_LENGTH = 8192
MAX_USER_AGENT_LENGTH = 4096
MAX_REFERER_LENGTH = 4096


@dataclass
class ParseStats:
    total_lines: int = 0
    success_count: int = 0
    fail_count: int = 0
    failed_samples: List[Tuple[int, str]] = None

    def __post_init__(self):
        if self.failed_samples is None:
            self.failed_samples = []


class NginxLogParser:
    MAX_FAILED_SAMPLES = 10

    def __init__(self, log_file: str):
        self.log_file = log_file
        self.log_pattern = re.compile(
            r'(?P<remote_addr>(?:\d{1,3}\.){3}\d{1,3}|[0-9a-fA-F:.]{3,45}) '
            r'- (?P<remote_user>[^ \[\]]{0,128}) '
            r'\[(?P<time_local>[^\]]{1,64})\] '
            r'"(?P<request_method>[A-Z]{3,10}) '
            r'(?P<request_uri>[^" ]{1,' + str(MAX_URI_LENGTH) + r'}) '
            r'(?P<server_protocol>HTTP/\d\.\d)" '
            r'(?P<status>[1-5]\d{2}) '
            r'(?P<body_bytes_sent>\d{1,20}) '
            r'"(?P<http_referer>[^"]{0,' + str(MAX_REFERER_LENGTH) + r'})" '
            r'"(?P<http_user_agent>[^"]{0,' + str(MAX_USER_AGENT_LENGTH) + r'})" '
            r'(?P<request_time>\d{1,10}\.\d{1,20})$'
        )

    def parse_line(self, line: str) -> Optional[Dict]:
        if len(line) > MAX_LINE_LENGTH:
            logger.warning(f"行长度超过限制 ({len(line)} > {MAX_LINE_LENGTH})，跳过")
            return None

        line_stripped = line.rstrip('\n')
        match = self.log_pattern.fullmatch(line_stripped)

        if match:
            data = match.groupdict()
            try:
                data['status'] = int(data['status'])
                data['body_bytes_sent'] = int(data['body_bytes_sent'])
                data['request_time'] = float(data['request_time'])
                data['time_local'] = datetime.strptime(
                    data['time_local'],
                    "%d/%b/%Y:%H:%M:%S %z"
                )
            except (ValueError, KeyError) as e:
                logger.debug(f"类型转换失败: {e}")
                return None
            return data
        return None

    def parse_stream(self) -> Iterator[Dict]:
        if not os.path.exists(self.log_file):
            raise FileNotFoundError(f"日志文件不存在: {self.log_file}")

        with open(self.log_file, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parsed = self.parse_line(line)
                if parsed:
                    yield parsed

    def parse_all(self) -> List[Dict]:
        logs = []
        for record in self.parse_stream():
            logs.append(record)
        return logs

    def parse_all_with_stats(self) -> Tuple[List[Dict], ParseStats]:
        stats = ParseStats()
        logs = []

        if not os.path.exists(self.log_file):
            raise FileNotFoundError(f"日志文件不存在: {self.log_file}")

        with open(self.log_file, 'r', encoding='utf-8', errors='ignore') as f:
            for line_num, line in enumerate(f, 1):
                stats.total_lines += 1
                parsed = self.parse_line(line)
                if parsed:
                    logs.append(parsed)
                    stats.success_count += 1
                else:
                    stats.fail_count += 1
                    if len(stats.failed_samples) < self.MAX_FAILED_SAMPLES:
                        line_preview = line.rstrip('\n')[:100]
                        stats.failed_samples.append((line_num, line_preview))

        if stats.total_lines > 0:
            success_rate = stats.success_count / stats.total_lines
            logger.info(
                f"解析完成: 总行数={stats.total_lines}, "
                f"成功={stats.success_count}, 失败={stats.fail_count}, "
                f"成功率={success_rate:.1%}"
            )
            if success_rate < 0.8:
                logger.warning(
                    f"解析成功率低于 80% ({success_rate:.1%})，"
                    f"请检查日志格式是否匹配"
                )

        return logs, stats

    def get_status_distribution(self, logs: List[Dict]) -> Dict[int, int]:
        status_count = {}
        for log in logs:
            status = log['status']
            status_count[status] = status_count.get(status, 0) + 1
        return status_count

    def get_response_time_stats(self, logs: List[Dict]) -> Dict[str, float]:
        if not logs:
            return {}

        times = [log['request_time'] for log in logs]
        return {
            'min': min(times),
            'max': max(times),
            'avg': sum(times) / len(times),
            'count': len(times)
        }


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description='解析 Nginx 日志文件')
    parser.add_argument('-f', '--file', required=True, help='Nginx 日志文件路径')
    parser.add_argument('-o', '--output', help='输出解析结果到 JSON 文件')
    parser.add_argument('-s', '--stats', action='store_true', help='显示统计信息')

    args = parser.parse_args()

    nginx_parser = NginxLogParser(args.file)
    
    print(f"正在解析日志文件: {args.file}")
    logs = nginx_parser.parse_all()
    print(f"成功解析 {len(logs)} 条日志记录")

    if args.stats:
        status_dist = nginx_parser.get_status_distribution(logs)
        time_stats = nginx_parser.get_response_time_stats(logs)
        
        print("\n状态码分布:")
        for status, count in sorted(status_dist.items()):
            print(f"  {status}: {count}")
        
        print("\n响应时间统计:")
        for key, value in time_stats.items():
            print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            for log in logs:
                log['time_local'] = log['time_local'].isoformat()
            json.dump(logs, f, ensure_ascii=False, indent=2)
        print(f"\n解析结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
