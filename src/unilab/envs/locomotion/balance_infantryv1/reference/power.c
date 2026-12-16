#include "power.h"
#include "referee.h"
#include "arm_math.h"
#include "detect_task.h"
#include "remote_control.h"
#include "pid.h"
//extern cap_measure_t cap_measure; // capacitor data structure
uint8_t cap_state = 0;

pid_type_def power_buff_pid;
extern DJIMotorInstance *RightMotor, *LeftMotor;


float limit_k(float x)
{
	if(x > 1)
	 x = 1;
	else if(x < 0)
	 x = 0;
	return  x;
}
void chassis_power_init(BalanceInfantry *chassis_power)//初始化函数---很重要
{
		if (chassis_power == NULL)
    {
        return;
    }
	  const static fp32 chassis_power_buffer_pid[3] = {CHASSIS_POWER_SUPERCAP_PID_KP, CHASSIS_POWER_SUPERCAP_PID_KI, CHASSIS_POWER_SUPERCAP_PID_KD};
		
		PID_init(&power_buff_pid, PID_POSITION, chassis_power_buffer_pid, CHASSIS_POWER_SUPERCAP_PID_MAX_OUT, CHASSIS_POWER_SUPERCAP_PID_MAX_IOUT);
}

	float k_yaw;
	float k_speed;
	float initial_total_power;
	float initial_give_power[2]; // initial power from PID calculation
	float U_speed,M_l,M_r;
	fp32 chassis_power_buffer = 0.0f;
void chassis_power_control(BalanceInfantry *chassis_power_control)
{
	float speed_;
	uint16_t max_power_limit = 75;
	fp32 chassis_max_power = 0;
	float input_power = 0;		 // input power from battery (referee system)
	initial_total_power = 0;
	fp32 scaled_give_power[2];

	fp32 chassis_power = 0.0f;


	const float Ct = 0.0000024424f;
	const float to_tor = 0.0002994f;
	fp32 k2 = 1.23e-07;//	/(to_tor*to_tor)					 
	fp32 k1 = 1.453e-07;//1.453e-07
	fp32 k3 = 1.45f;

  	get_chassis_power_and_buffer(&chassis_power, &chassis_power_buffer, &chassis_max_power);
	PID_calc(&power_buff_pid, chassis_power_buffer, 60);
	input_power = max_power_limit; // Input power floating at maximum power - power_buff_pid.out
	
	chassis_max_power = input_power;
	float tor[2] = {chassis_power_control->output_current_l,chassis_power_control->output_current_r};
	float motor_speed[2] = {LeftMotor->measure.rpm,-RightMotor->measure.rpm};
	for (uint8_t i = 0; i < 2; i++) // first get all the initial motor power and total motor power
	{
		initial_give_power[i] = Ct*tor[i] * (motor_speed[i]) +
								k1 *motor_speed[i]*motor_speed[i] +
								k2 * tor[i] * tor[i] +
								k3;

		if (initial_give_power[i] < 0) // negative power not included (transitory)
		{
				initial_total_power += 0;
		}
		else{
			initial_total_power += initial_give_power[i];
		}
	}
	
	U_speed = 0;
	M_l = 0;
	M_r = 0;
	
	//分离出产生位移的力矩
		for (uint8_t j = 2; j < 4; j++)
		{
			U_speed += chassis_power_control->K_l[0][j] * (chassis_power_control->target_vector[j] - chassis_power_control->state_vector_l[j]);
			U_speed += chassis_power_control->K_r[0][j] * (chassis_power_control->target_vector[j] - chassis_power_control->state_vector_r[j]);
			U_speed = U_speed/2;
		}
		
		//分离出控制theta和phi的力矩
		for (uint8_t j = 0; j < 2; j++)
		{
			M_l += chassis_power_control->K_l[0][j] * (chassis_power_control->target_vector[j] - chassis_power_control->state_vector_l[j]);
			M_r += chassis_power_control->K_r[0][j] * (chassis_power_control->target_vector[j] - chassis_power_control->state_vector_r[j]);
		}
		for (uint8_t j = 4; j < 6; j++)
		{
			M_l += chassis_power_control->K_l[0][j] * (chassis_power_control->target_vector[j] - chassis_power_control->state_vector_l[j]);
			M_r += chassis_power_control->K_r[0][j] * (chassis_power_control->target_vector[j] - chassis_power_control->state_vector_r[j]);
		}
		k2 = 1.23e-07 / (to_tor*to_tor);
	if (initial_total_power > chassis_max_power) // determine if larger than max power
	{
		chassis_power_control->chassis_power_flag = 1;
		float k = (2 *(U_speed) *M3508TORQUEPROPORTION)/(chassis_power_control->Left_current + chassis_power_control->Right_current);
		float A = k2*(2*k*k + 2);
		float B = 2*k2*(k + 1)*M_l + 2*k2*(k - 1)*M_r + motor_speed[0]*(k + 1) + motor_speed[1] * (k - 1);
		float C = motor_speed[0] * M_l + motor_speed[1] * M_r + k1*(motor_speed[0]*motor_speed[0] + motor_speed[1]*motor_speed[1]) + k2*(M_r*M_r + M_l*M_l) + k3 - chassis_max_power;
		float delta = B*B - 4*A*C;
		float sqrt_delta = 0;
		arm_sqrt_f32(delta,&sqrt_delta);
		if(delta > 0)
		{
			float x1 = (-B + sqrt_delta)/(2*A);
			float x2 = (-B - sqrt_delta)/(2*A);
			if(x1*(chassis_power_control->Left_current + chassis_power_control->Right_current) > 0 && x2 * (chassis_power_control->Left_current + chassis_power_control->Right_current) > 0)
			{
				float x = fabs(x1) > fabs(x2) ? x1 : x2;
				k_yaw = 2 *( x *M3508TORQUEPROPORTION)/ (chassis_power_control->Left_current + chassis_power_control->Right_current);
				speed_ = k * x;
				k_speed = speed_ /U_speed ;
				
			}
			else if(x1 * (chassis_power_control->Left_current + chassis_power_control->Right_current) < 0 || x2 * (chassis_power_control->Left_current + chassis_power_control->Right_current) < 0)
			{
				if(x1 * (chassis_power_control->Left_current + chassis_power_control->Right_current) > 0)
				{
					k_yaw = 2 *  x1 *M3508TORQUEPROPORTION / (chassis_power_control->Left_current + chassis_power_control->Right_current);
					speed_ = k * x1;
					k_speed = speed_ /U_speed ;
				}
				else if(x2 * (chassis_power_control->Left_current + chassis_power_control->Right_current) > 0)
				{
					k_yaw = 2 * ( x2 *M3508TORQUEPROPORTION)/ (chassis_power_control->Left_current + chassis_power_control->Right_current);
					speed_ = k * x2;
					k_speed = speed_ /U_speed ;
				}
				else 
				{
					k_yaw = 0;
					speed_ = 0;
					k_speed = 0 ;
				}
			}
		 }
		else 
		{
			float x = -B/(2*A);
			if(x * (chassis_power_control->Left_current + chassis_power_control->Right_current) > 0)
			{
				k_yaw = 2 * ( x *M3508TORQUEPROPORTION)/ (chassis_power_control->Left_current + chassis_power_control->Right_current);
				speed_ = k * x;
				k_speed = speed_ /U_speed ;
			}
			else 
			{
				k_yaw = 0;
				speed_ = 0;
				k_speed = 0 ;
			}
		}
	}
	else{
		k_yaw = 1;
		k_speed = 1;
		chassis_power_control->chassis_power_flag = 0;
	}
	k_yaw = limit_k(k_yaw);
	k_speed = limit_k(k_speed);
	chassis_power_control->output_torque_l[0] = M_l +  U_speed * k_speed;
	chassis_power_control->output_torque_r[0] = M_r +  U_speed * k_speed;
	chassis_power_control->Right_current = chassis_power_control->Right_current * k_yaw;
	chassis_power_control->Left_current = chassis_power_control->Left_current * k_yaw;
}
