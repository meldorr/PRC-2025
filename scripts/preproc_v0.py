from resqu import FlightSet
from resqu.preprocessor import Preprocessor
import resqu.make_dataset as md

import click

@click.command
@click.option("-j", "--jobs", default=8, help="number of jobs")
@click.option(
    "-s", "--set", prompt="(train, rank, final)", help="train, rank, or final dataset"
)
def main(jobs, set):
    flight_set = FlightSet[set.upper()]    
    proc = Preprocessor(jobs=jobs, flight_set=flight_set, version=0)
    proc.run_pipe(Preprocessor.pipe_v0)
    # df = md.run_proc(md.process_flight_agg, proc.preproc_dir, flight_set)
    # proc_train = Preprocessor(jobs=20, flight_set=FlightSet.TRAIN, version=0)
    # proc_train.run_pipe(Preprocessor.pipe_v0)

    # proc_rank = Preprocessor(jobs=20, flight_set=FlightSet.RANK, version=0)
    # proc_rank.run_pipe(Preprocessor.pipe_v0)
    
    # proc_final = Preprocessor(jobs=20, flight_set=FlightSet.RANK, version=0)
    # proc_final.run_pipe(Preprocessor.pipe_v0)

if __name__=="__main__":
    main()