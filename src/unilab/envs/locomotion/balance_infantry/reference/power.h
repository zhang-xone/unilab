#ifndef POWER_H
#define POWER_H
#include "chassis_task.h"

#define CHASSIS_POWER_SUPERCAP_PID_KP 20.0f
#define CHASSIS_POWER_SUPERCAP_PID_KI 0.0f
#define CHASSIS_POWER_SUPERCAP_PID_KD 10.0f
#define CHASSIS_POWER_SUPERCAP_PID_MAX_OUT 130.0f  //6.0f
#define CHASSIS_POWER_SUPERCAP_PID_MAX_IOUT 5.2f


void chassis_power_init(BalanceInfantry *chassis_power);
void chassis_power_control(BalanceInfantry *chassis_power_control);
#endif

