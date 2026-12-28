from files import ROOT
import csv
import numpy as np


def main():
    rng = np.random.default_rng(42)
    with (ROOT/'data/pay.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['tenure','education_years','role','annual_pay'])
        for _ in range(1000):
            years = int(rng.integers(0,26))
            education = int(rng.choice([12,14,16,18]))
            role = rng.choice(['operations','sales','technical'])
            pay = 2400+95*years+120*(education-12)
            pay += {'sales':260,'technical':510,'operations':0}[role]
            pay += rng.normal(0,180+years*16)
            writer.writerow([years,education,role,round(pay)])


if __name__ == '__main__':
    main()
