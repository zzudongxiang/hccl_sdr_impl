import os
import re
import sys
from tqdm import tqdm

ID_ALIGN = 7
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

class logObject:
    def __init__(self, line):
        self.status = self.user_code = self.error = False
        log_match = re.match(r'\[(.*?)\] ?(.*?) ?\((\d+), ?(.*?)\) ?: ?(.*?) ?\[(.*?)\] ?(.*)', line)
        if log_match:
            self.type = self.get_type(log_match.group(1).upper())
            self.module = log_match.group(2)
            self.pid = str(int(log_match.group(3))).rjust(ID_ALIGN)
            self.tag = log_match.group(4)
            self.time = self.get_time(log_match.group(5))
            self.file = log_match.group(6)
            self.msg = log_match.group(7)
            hccl_match = re.match(r' ?\[(\d+)\] ?(.*)', self.msg)
            if hccl_match:
                try:
                    self.file = os.path.relpath(self.file, ROOT_DIR)
                except:
                    pass
                self.tid = str(int(hccl_match.group(1))).rjust(ID_ALIGN)
                self.msg = hccl_match.group(2)
            else:
                self.tid = self.pid
            self.user_code = ROOT_DIR in line
            self.error = "[ERROR]" in line
            self.status = True
            
        self.line = line

    def get_time(self, time):
        time_slice = re.split(r'\-|\.|\:', time)
        if len(time_slice) == 8:
            date = f"{time_slice[0]}-{time_slice[1]}-{time_slice[2]}"
            time = f"{time_slice[3]}:{time_slice[4]}:{time_slice[5]}.{time_slice[6]}{time_slice[7]}"
            return f"{date} {time}"
        else:
            return time

    def get_type(self, type):
        if type == "ERROR":
            type_code = "E"
        elif type == "WARNING":
            type_code = "W"
        elif type == "INFO":
            type_code = "I"
        elif type == "DEBUG":
            type_code = "D"
        else:
            type_code = type
        return type_code

    def __str__(self):
        return f"[{self.time}] {self.pid} {self.tid} {self.type} {self.module} {self.file}, {self.msg}\n"

def main(log_file):
    prt_error = 0
    with open(log_file, "r") as f:
        lines = f.readlines()
    dir_path = os.path.dirname(log_file)
    base_name = os.path.basename(log_file)
    with open(os.path.join(dir_path, base_name.replace(".log", "_filtered.log")), "w+") as f:
        for line in tqdm(lines):
            log_object = logObject(line)
            if log_object.user_code:
                f.write(str(log_object))
            if log_object.error:
                prt_error += 1
        if prt_error > 0:
            print(f"\033[31m {prt_error} [ERROR] in log file\033[0m")
    print("log file saved to: ", dir_path)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python filter_log.py <log_file>")
        sys.exit(1)
    main(sys.argv[1])
