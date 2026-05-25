#include <iostream>
#include <cmath>
#include <string>
#include <vector>
#include <fstream> 
#include <sstream>   
#include <algorithm> 
#include <mpi.h>
#include <boost/multiprecision/cpp_dec_float.hpp>

using namespace std;
using namespace boost::multiprecision;

using BigFloat = cpp_dec_float_100;

const BigFloat PI("3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679");
const BigFloat INV_SQRT_2PI = 1 / sqrt(2 * PI);

BigFloat gauss(BigFloat x) {
    BigFloat power = -(x * x) / 2;
    return INV_SQRT_2PI * exp(power);
}

string formatForExcel(double val) {
    ostringstream oss;
    oss << val;
    string s = oss.str();
    replace(s.begin(), s.end(), '.', ',');
    return s;
}

void MPI_Calculate_Data_Distribution(int mpi_rank, int mpi_size, int total_N, int& out_start_index, int& out_end_index) {
    int mpi_local_chunk = total_N / mpi_size;
    out_start_index = mpi_rank * mpi_local_chunk;
    out_end_index = (mpi_rank == mpi_size - 1) ? total_N : out_start_index + mpi_local_chunk;
}


BigFloat MPI_Compute_Local_Process_Sum(BigFloat a, BigFloat b, BigFloat h, int mpi_rank, int mpi_size, int start_idx, int end_idx) {
    BigFloat mpi_local_sum = 0;

    
    if (mpi_rank == 0) mpi_local_sum += gauss(a);
    if (mpi_rank == mpi_size - 1) mpi_local_sum += gauss(b);

   
    for (int i = start_idx + 1; i < end_idx; i++) {
        BigFloat x = a + i * h;
        if (i % 2 == 0) {
            mpi_local_sum += 2 * gauss(x);
        }
        else {
            mpi_local_sum += 4 * gauss(x);
        }
    }

    if (start_idx != end_idx) {
        mpi_local_sum = mpi_local_sum * (h / 3);
    }
    return mpi_local_sum;
}


int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int mpi_rank, mpi_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    double start_time;
    if (mpi_rank == 0) start_time = MPI_Wtime();

    BigFloat a = -5.0;
    BigFloat b = 5.0;
    int N = 2000000;
    if (N % 2 != 0) N++;
    BigFloat h = (b - a) / N;

    

    int mpi_local_start, mpi_local_end;

    
    MPI_Calculate_Data_Distribution(mpi_rank, mpi_size, N, mpi_local_start, mpi_local_end);

   
    BigFloat local_sum = MPI_Compute_Local_Process_Sum(a, b, h, mpi_rank, mpi_size, mpi_local_start, mpi_local_end);

   

    string local_sum_str = local_sum.str(100);
    int str_length = local_sum_str.length();

    if (mpi_rank == 0) {
        BigFloat total_sum = local_sum;

      
        for (int p = 1; p < mpi_size; p++) {
            int recv_len;
            MPI_Recv(&recv_len, 1, MPI_INT, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            vector<char> buffer(recv_len + 1);
            MPI_Recv(buffer.data(), recv_len, MPI_CHAR, p, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            buffer[recv_len] = '\0';

            BigFloat received_sum(buffer.data());
            total_sum += received_sum;
        }

        double end_time = MPI_Wtime();

        cout.precision(100);
        cout << "--- MPI INTEGRATION RESULTS ---" << endl;
        cout << "MPI Processes used: " << mpi_size << endl;
        cout << "Total Steps (N)   : " << N << endl;
        cout << "Final Integral    : " << total_sum << endl;
        cout << "Time taken        : " << end_time - start_time << " seconds" << endl;
        cout << "-------------------------------" << endl;
    }
    else {
       
        MPI_Send(&str_length, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
        MPI_Send(local_sum_str.c_str(), str_length, MPI_CHAR, 0, 1, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}